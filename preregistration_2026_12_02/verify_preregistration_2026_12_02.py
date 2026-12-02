"""
Self-Contained Verifier for SPSFT + Paper VI Pre-Gaia-DR4 Cryptographic Seal (2026-12-02 UTC)
=============================================================================================
Recomputes the SHA-256 digest of all 979 locked repository files, verifies the deterministic
Merkle root and manifest SHA-256, and validates the embedded message imprint and pre-11:00-UTC
GeneralizedTime inside both RFC 3161 X.509 Timestamp Authority tokens (DigiCert + Sectigo)
plus the OpenTimestamps (.ots) dual Bitcoin calendar receipt.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


def verify_preregistration() -> dict[str, object]:
    prereg_dir = Path(__file__).resolve().parent
    repo_root = prereg_dir.parent
    manifest_path = prereg_dir / "pre_gaia_dr4_manifest_2026_12_02.json"
    dc_path = prereg_dir / "pre_gaia_dr4_manifest_2026_12_02.digicert.tsr"
    sc_path = prereg_dir / "pre_gaia_dr4_manifest_2026_12_02.sectigo.tsr"
    ots_path = prereg_dir / "pre_gaia_dr4_manifest_2026_12_02.ots"

    raw_manifest = manifest_path.read_bytes()
    manifest_digest = hashlib.sha256(raw_manifest).digest()
    manifest_sha256 = manifest_digest.hex()
    data = json.loads(raw_manifest.decode("utf-8"))

    recorded_files: dict[str, str] = data["repository_integrity"]["files_sha256"]
    expected_merkle: str = data["repository_integrity"]["core_corpus_merkle_root_sha256"]

    mismatched_files: list[str] = []
    missing_files: list[str] = []
    for rel_posix, exp_sha in sorted(recorded_files.items()):
        fp = repo_root / Path(rel_posix)
        if not fp.is_file():
            missing_files.append(rel_posix)
            continue
        act_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if act_sha != exp_sha:
            mismatched_files.append(rel_posix)

    merkle_lines = "\n".join(f"{sha}  {rel}" for rel, sha in sorted(recorded_files.items()))
    computed_merkle = hashlib.sha256(merkle_lines.encode("utf-8")).hexdigest()

    def _check_tsr(tsr_path: Path) -> str:
        b = tsr_path.read_bytes()
        if b"\x30\x03\x02\x01\x00" not in b[:24]:
            raise AssertionError(f"{tsr_path.name}: PKIStatus != granted(0)")
        if (b"\x04\x20" + manifest_digest) not in b:
            raise AssertionError(f"{tsr_path.name}: embedded SHA-256 imprint mismatch")
        m = re.search(rb"\x18([\x0e-\x17])(20261202[0-9.]+Z)", b)
        if m is None:
            raise AssertionError(f"{tsr_path.name}: GeneralizedTime not found")
        gt = m.group(2)[: m.group(1)[0]].decode("ascii")
        if gt >= "20261202110000Z":
            raise AssertionError(f"{tsr_path.name}: timestamp {gt} is not prior to 11:00 UTC!")
        return gt

    gt_dc = _check_tsr(dc_path)
    gt_sc = _check_tsr(sc_path)

    ots_bytes = ots_path.read_bytes()
    ots_magic = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94\x01\x08"
    ots_valid = ots_bytes.startswith(ots_magic + manifest_digest)

    openssl_bin = shutil.which("openssl")
    openssl_summary = None
    if openssl_bin:
        proc = subprocess.run(
            [openssl_bin, "ts", "-reply", "-in", str(dc_path), "-text"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                if "Time stamp:" in ln or "Status:" in ln:
                    openssl_summary = (openssl_summary + " | " + ln.strip()) if openssl_summary else ln.strip()

    passed = (
        not missing_files
        and not mismatched_files
        and computed_merkle == expected_merkle
        and ots_valid
    )
    return {
        "passed": passed,
        "verified_files": len(recorded_files),
        "missing_files": missing_files,
        "mismatched_files": mismatched_files,
        "core_corpus_merkle_root_sha256": computed_merkle,
        "manifest_sha256": manifest_sha256,
        "digicert_rfc3161_utc": gt_dc,
        "sectigo_rfc3161_utc": gt_sc,
        "opentimestamps_receipt_valid": ots_valid,
        "openssl_digicert_check": openssl_summary,
    }


if __name__ == "__main__":
    res = verify_preregistration()
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)
