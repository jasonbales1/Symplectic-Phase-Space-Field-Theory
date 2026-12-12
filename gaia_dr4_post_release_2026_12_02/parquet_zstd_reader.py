"""
Fast, Zero-Dependency Parquet v1 Column Reader (Thrift TCompactProtocol + Signed libzstd.dll)
=============================================================================================
Reads flat primitive columns (INT32, INT64, FLOAT, DOUBLE, BOOLEAN, BYTE_ARRAY) encoded with
PLAIN, PLAIN_DICTIONARY, and RLE/BIT_PACKED definition levels & dictionary indices from
official ESA Gaia DR4 Apache Parquet (`parquet-mr 1.17.0`, ZSTD) shards.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np


_ZSTD_DLL_PATHS = (
    r"C:\Users\jason\AppData\Local\GitHubDesktop\app-3.7.1\resources\app\git\ucrt64\bin\libzstd.dll",
    r"C:\Users\jason\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\ucrt64\bin\libzstd.dll",
)
_ZSTD_LIB = None
for _p in _ZSTD_DLL_PATHS:
    if Path(_p).exists():
        _ZSTD_LIB = ctypes.CDLL(_p)
        _ZSTD_LIB.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        _ZSTD_LIB.ZSTD_decompress.restype = ctypes.c_size_t
        _ZSTD_LIB.ZSTD_isError.argtypes = [ctypes.c_size_t]
        _ZSTD_LIB.ZSTD_isError.restype = ctypes.c_uint
        break
assert _ZSTD_LIB is not None, "Signed libzstd.dll not found!"


def zstd_decompress(comp: bytes, uncomp_size: int) -> bytes:
    if uncomp_size == 0:
        return b""
    out = ctypes.create_string_buffer(uncomp_size)
    rc = _ZSTD_LIB.ZSTD_decompress(out, uncomp_size, comp, len(comp))
    if _ZSTD_LIB.ZSTD_isError(rc) or rc != uncomp_size:
        raise RuntimeError(f"ZSTD_decompress failed: rc={rc}, expected={uncomp_size}")
    return out.raw


class CompactReader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos

    def read_byte(self) -> int:
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def read_varint(self) -> int:
        res = 0
        shift = 0
        buf = self.buf
        pos = self.pos
        while True:
            b = buf[pos]
            pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                self.pos = pos
                return res
            shift += 7

    def read_zigzag(self) -> int:
        n = self.read_varint()
        return (n >> 1) ^ -(n & 1)

    def read_binary(self) -> bytes:
        ln = self.read_varint()
        out = self.buf[self.pos : self.pos + ln]
        self.pos += ln
        return out

    def read_struct(self) -> dict[int, Any]:
        fields: dict[int, Any] = {}
        last_id = 0
        while True:
            hdr = self.read_byte()
            if hdr == 0:
                return fields
            delta = (hdr >> 4) & 0x0F
            t = hdr & 0x0F
            fid = (last_id + delta) if delta else self.read_zigzag()
            last_id = fid
            fields[fid] = self.read_val(t)

    def read_list(self) -> list[Any]:
        hdr = self.read_byte()
        cnt = (hdr >> 4) & 0x0F
        et = hdr & 0x0F
        if cnt == 15:
            cnt = self.read_varint()
        return [self.read_val(et) for _ in range(cnt)]

    def read_map(self) -> dict[Any, Any]:
        cnt = self.read_varint()
        if cnt == 0:
            return {}
        kv = self.read_byte()
        kt, vt = (kv >> 4) & 0x0F, kv & 0x0F
        return {self.read_val(kt): self.read_val(vt) for _ in range(cnt)}

    def read_val(self, t: int) -> Any:
        if t == 1:
            return True
        if t == 2:
            return False
        if t == 3:
            return self.read_byte()
        if t in (4, 5, 6):
            return self.read_zigzag()
        if t == 7:
            v = struct.unpack_from("<d", self.buf, self.pos)[0]
            self.pos += 8
            return v
        if t == 8:
            return self.read_binary()
        if t in (9, 10):
            return self.read_list()
        if t == 11:
            return self.read_map()
        if t == 12:
            return self.read_struct()
        raise ValueError(f"Unknown Thrift compact type {t}")


def decode_rle_bitpacked_hybrid(buf: bytes, pos: int, bit_width: int, count: int, has_len_prefix: bool) -> tuple[np.ndarray, int]:
    """Decodes Parquet RLE / bit-packed hybrid integer stream of `count` elements."""
    if count == 0:
        return np.empty(0, dtype=np.int32), pos
    if bit_width == 0:
        if has_len_prefix:
            length = struct.unpack_from("<I", buf, pos)[0]
            return np.zeros(count, dtype=np.int32), pos + 4 + length
        return np.zeros(count, dtype=np.int32), pos

    if has_len_prefix:
        byte_len = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        end_pos = pos + byte_len
    else:
        end_pos = len(buf)

    out = np.empty(count, dtype=np.int32)
    out_idx = 0
    byte_width = (bit_width + 7) // 8
    mask = (1 << bit_width) - 1

    while out_idx < count and pos < end_pos:
        # Read unsigned varint header:
        hdr = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            hdr |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7

        if (hdr & 1) == 0:
            # RLE run:
            run_len = hdr >> 1
            val = int.from_bytes(buf[pos : pos + byte_width], "little", signed=False)
            pos += byte_width
            take = min(run_len, count - out_idx)
            out[out_idx : out_idx + take] = val
            out_idx += take
        else:
            # Bit-packed run of (hdr >> 1) groups of 8 values:
            num_groups = hdr >> 1
            total_vals = num_groups * 8
            total_bytes = num_groups * bit_width
            chunk = buf[pos : pos + total_bytes]
            pos += total_bytes
            big_int = int.from_bytes(chunk, "little", signed=False)
            take = min(total_vals, count - out_idx)
            for k in range(take):
                out[out_idx + k] = (big_int >> (k * bit_width)) & mask
            out_idx += take

    if has_len_prefix:
        pos = end_pos
    assert out_idx == count, f"RLE decoded {out_idx} != {count}"
    return out, pos


def _decode_plain_values(buf: bytes, pos: int, ptype: int, n_vals: int) -> tuple[Any, int]:
    if n_vals == 0:
        if ptype == 6:
            return [], pos
        dt_map = {0: np.bool_, 1: np.int32, 2: np.int64, 4: np.float32, 5: np.float64}
        return np.empty(0, dtype=dt_map[ptype]), pos
    if ptype == 0:  # BOOLEAN (bit-packed LSB first)
        n_bytes = (n_vals + 7) // 8
        bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8, count=n_bytes, offset=pos), bitorder="little")[:n_vals]
        return bits.astype(np.bool_), pos + n_bytes
    if ptype == 1:  # INT32
        arr = np.frombuffer(buf, dtype="<i4", count=n_vals, offset=pos).copy()
        return arr, pos + 4 * n_vals
    if ptype == 2:  # INT64
        arr = np.frombuffer(buf, dtype="<i8", count=n_vals, offset=pos).copy()
        return arr, pos + 8 * n_vals
    if ptype == 4:  # FLOAT
        arr = np.frombuffer(buf, dtype="<f4", count=n_vals, offset=pos).copy()
        return arr, pos + 4 * n_vals
    if ptype == 5:  # DOUBLE
        arr = np.frombuffer(buf, dtype="<f8", count=n_vals, offset=pos).copy()
        return arr, pos + 8 * n_vals
    if ptype == 6:  # BYTE_ARRAY
        vals = []
        for _ in range(n_vals):
            ln = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            vals.append(buf[pos : pos + ln].decode("utf-8", errors="replace"))
            pos += ln
        return vals, pos
    raise ValueError(f"Unsupported Parquet physical type {ptype}")


def read_parquet_columns(path: Path, columns: list[str] | None = None) -> dict[str, np.ndarray | list[Any]]:
    """Reads requested flat columns from a Parquet v1/v2 file."""
    raw = path.read_bytes()
    assert raw[:4] == b"PAR1" and raw[-4:] == b"PAR1", f"Invalid Parquet magic in {path}"
    flen = struct.unpack_from("<I", raw, len(raw) - 8)[0]
    meta = CompactReader(raw, len(raw) - 8 - flen).read_struct()

    schema_elems = meta[2]
    # Compute max_def_level for each leaf column (root has num_children at field 5):
    # For flat top-level columns (field_repetition_type: 0=REQUIRED, 1=OPTIONAL, 2=REPEATED):
    leaf_max_def: dict[str, int] = {}
    leaf_max_rep: dict[str, int] = {}

    idx = 0

    def _walk(prefix: list[str], cur_def: int, cur_rep: int) -> None:
        nonlocal idx
        elem = schema_elems[idx]
        idx += 1
        name = elem[4].decode("utf-8")
        rep_type = elem.get(3, None)  # None on root
        next_def = cur_def + (1 if rep_type in (1, 2) else 0)
        next_rep = cur_rep + (1 if rep_type == 2 else 0)
        next_path = prefix + ([name] if prefix or rep_type is not None else [])
        n_child = elem.get(5, 0)
        if n_child == 0:
            col_key = ".".join(next_path)
            leaf_max_def[col_key] = next_def
            leaf_max_rep[col_key] = next_rep
        else:
            for _ in range(n_child):
                _walk(next_path, next_def, next_rep)

    _walk([], 0, 0)

    want = set(columns) if columns is not None else None
    result_chunks: dict[str, list[Any]] = {}

    for rg in meta.get(4, []):
        for col_chunk in rg[1]:
            cmd = col_chunk[3]
            cname = ".".join(p.decode("utf-8") for p in cmd[3])
            if want is not None and cname not in want:
                continue
            if leaf_max_rep.get(cname, 0) > 0:
                # Skip repeated nested list columns unless explicitly requested
                continue

            ptype = cmd[1]
            codec = cmd[4]
            num_values_chunk = cmd[5]
            data_page_offset = cmd[9]
            dict_page_offset = cmd.get(11, None)
            pos = dict_page_offset if (dict_page_offset is not None and dict_page_offset > 0) else data_page_offset

            max_def = leaf_max_def[cname]
            def_bw = max(1, (max_def).bit_length()) if max_def > 0 else 0

            dict_vals = None
            col_parts: list[Any] = []
            read_vals = 0

            if num_values_chunk == 0:
                result_chunks.setdefault(cname, [])
                continue

            while read_vals < num_values_chunk:
                rdr = CompactReader(raw, pos)
                phdr = rdr.read_struct()
                pos = rdr.pos
                page_type = phdr[1]  # 0=DATA_PAGE, 2=DICTIONARY_PAGE, 3=DATA_PAGE_V2
                uncomp_sz = phdr[2]
                comp_sz = phdr[3]
                comp_bytes = raw[pos : pos + comp_sz]
                pos += comp_sz

                if codec == 0:
                    page_buf = comp_bytes
                elif codec == 6:
                    page_buf = zstd_decompress(comp_bytes, uncomp_sz)
                else:
                    raise ValueError(f"Unsupported codec {codec} on column {cname}")

                if page_type == 2:  # DICTIONARY_PAGE
                    dh = phdr[7]
                    n_dict = dh[1]
                    dict_vals, _ = _decode_plain_values(page_buf, 0, ptype, n_dict)
                elif page_type == 0:  # DATA_PAGE v1
                    dph = phdr[5]
                    n_page = dph[1]
                    val_enc = dph[2]  # 0=PLAIN, 2=PLAIN_DICTIONARY, 8=RLE_DICTIONARY
                    p_off = 0

                    if max_def > 0:
                        def_levels, p_off = decode_rle_bitpacked_hybrid(page_buf, p_off, def_bw, n_page, has_len_prefix=True)
                        non_null_mask = def_levels == max_def
                        n_non_null = int(np.sum(non_null_mask))
                    else:
                        non_null_mask = None
                        n_non_null = n_page

                    if val_enc in (2, 8):  # Dictionary encoded
                        assert dict_vals is not None, f"Missing dictionary for {cname}"
                        if n_non_null > 0:
                            idx_bw = page_buf[p_off]
                            p_off += 1
                            indices, p_off = decode_rle_bitpacked_hybrid(page_buf, p_off, idx_bw, n_non_null, has_len_prefix=False)
                        else:
                            indices = np.empty(0, dtype=np.int32)
                        if isinstance(dict_vals, list):
                            nn_vals = [dict_vals[i] for i in indices]
                        else:
                            nn_vals = dict_vals[indices]
                    elif val_enc == 0:  # PLAIN
                        nn_vals, p_off = _decode_plain_values(page_buf, p_off, ptype, n_non_null)
                    else:
                        raise ValueError(f"Unsupported value encoding {val_enc} on {cname}")

                    # Assemble full page array with NaNs / None for nulls:
                    if non_null_mask is None:
                        full_page = nn_vals
                    else:
                        if ptype in (4, 5, 1, 0):
                            full_page = np.full(n_page, np.nan, dtype=np.float64)
                            full_page[non_null_mask] = nn_vals
                        elif ptype == 2:
                            # Keep exact int64 when no nulls; otherwise object/int64 with -1 sentinel if needed:
                            if n_non_null == n_page:
                                full_page = nn_vals
                            else:
                                full_page = np.full(n_page, -999999999999999999, dtype=np.int64)
                                full_page[non_null_mask] = nn_vals
                        else:
                            full_page = [None] * n_page
                            j = 0
                            for i_row, ok in enumerate(non_null_mask):
                                if ok:
                                    full_page[i_row] = nn_vals[j]
                                    j += 1

                    col_parts.append(full_page)
                    read_vals += n_page
                else:
                    raise ValueError(f"Unsupported page_type {page_type} on {cname}")

            result_chunks.setdefault(cname, []).extend(col_parts)

    out_dict: dict[str, np.ndarray | list[Any]] = {}
    for cname, parts in result_chunks.items():
        if not parts:
            out_dict[cname] = np.empty(0, dtype=np.int64)
        elif isinstance(parts[0], list):
            merged: list[Any] = []
            for p in parts:
                merged.extend(p)
            out_dict[cname] = merged
        else:
            out_dict[cname] = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return out_dict


if __name__ == "__main__":
    import time
    t0 = time.time()
    fp = Path(r"C:\Users\jason\.gemini\antigravity\brain\cbffcc3e-6597-4955-95fb-e8717d4a75e3\scratch\gaia_dr4_pilot\NssResolvedPair_000_001_001.parquet")
    cols = [
        "source_id", "source_id_secondary", "solution_type", "parallax", "parallax_error",
        "parallax_significance", "separation", "separation_au", "pmra_diff", "pmra_diff_error",
        "pmdec_diff", "pmdec_diff_error", "tuwe_primary", "tuwe_secondary",
        "rv_primary_used_in_astrometry", "rv_secondary_used_in_astrometry",
        "total_mass_from_separation_au", "primary_inv_companion_mass_low_lim", "secondary_inv_companion_mass_low_lim",
    ]
    d = read_parquet_columns(fp, cols)
    dt = time.time() - t0
    print(f"Decoded {len(d['source_id'])} rows x {len(d)} cols in {dt*1000:.1f} ms!")
    from collections import Counter
    print("solution_type counts:", dict(Counter(d["solution_type"])))
    mask = (d["parallax"] >= 4.0) & (d["separation_au"] >= 300.0) & (d["separation_au"] <= 30000.0)
    idxs = np.where(mask)[0]
    print(f"Nearby pairs (d <= 250 pc, 300..30000 AU) in region=000: {len(idxs)}")
    for i in idxs[:10]:
        print(
            f"  id1={d['source_id'][i]} id2={d['source_id_secondary'][i]} | {d['solution_type'][i]:22s} | "
            f"plx={d['parallax'][i]:6.2f} mas | sep={d['separation_au'][i]:8.1f} AU | "
            f"dpm=({d['pmra_diff'][i]:+6.2f},{d['pmdec_diff'][i]:+6.2f}) mas/yr | "
            f"tuwe=({d['tuwe_primary'][i]:.2f},{d['tuwe_secondary'][i]:.2f}) | M_tot={d['total_mass_from_separation_au'][i]:.2f} Msun"
        )
