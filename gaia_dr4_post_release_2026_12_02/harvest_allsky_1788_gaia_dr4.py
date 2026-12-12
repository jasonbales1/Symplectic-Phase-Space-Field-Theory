"""
Complete 100% All-Sky (1,788 / 1,788 Regions) Live Gaia DR4 Wide-Binary Confrontation
=====================================================================================
Streams ALL 1,788 official HEALPix regions of ESA Gaia DR4 (`GaiaSourceWithRv` + all 4
NSS binary/multiplicity veto tables = 8,910 official Parquet files, 100% MD5-verified
against ESA's `_MD5SUM.txt`), retains all d <= 250 pc Solar-neighborhood stars (~1.45M
stars in ~180 MB RAM), and runs ONE SINGLE GLOBAL ALL-SKY 3D `cKDTree` with zero HEALPix
region-boundary edge loss and exact cross-boundary 3D neighbor isolation!

Evaluates BOTH:
  - Pure isotropic thermal p(e)=2e Newtonian baseline (v_hat = 1.000), AND
  - Hwang, Ting & Zakamska (2022 MNRAS 512, 3383) empirical Gaia eccentricity-separation
    evolution alpha(s) baseline (where superthermal alpha ~ 1.3 at >10 kAU shifts pure
    Newtonian v_hat_Newt(13 kAU) to ~0.982),
against pre-registered SPSFT QUMOND + Solar External Field Effect (+8.8% to +12.7% boost
over the Newtonian orbital distribution across 10-20 kAU) and Unscreened MOND (+46.2%).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

SCRATCH_DIR = Path(r"C:\Users\jason\.gemini\antigravity\brain\cbffcc3e-6597-4955-95fb-e8717d4a75e3\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

from parquet_zstd_reader import read_parquet_columns
from run_live_gaia_dr4_wide_binary_audit import (
    BPRP0_RIDGE_NODES,
    CDN_BASE,
    GS_COLS,
    K_KMS,
    MG0_MASS_NODES,
    MG0_RIDGE_NODES,
    MSUN_NODES,
    OUT_DIR,
    VC_1AU_KMS,
    _download_and_verify_bytes,
    _galactic_lat_deg,
    _sky_basis,
    analyze_sample,
    fetch_md5_manifest,
)


def extract_near_stars_from_region(
    reg_key: str,
    manifests: dict[str, dict[str, tuple[str, str]]],
) -> dict[str, Any]:
    """Downloads & MD5-verifies 1 region, returning compact numpy arrays for d <= 250 pc stars."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gs_rel, gs_md5 = manifests["gsrv"][reg_key]
        p_gs = _download_and_verify_bytes(gs_rel, gs_md5, tmp)
        gs = read_parquet_columns(p_gs, GS_COLS)

        n_tot = len(gs["source_id"])
        plx = gs["parallax"]
        keep = (
            np.isfinite(plx)
            & (plx >= 4.0)  # d <= 250 pc
            & (gs["parallax_over_error"] >= 20.0)
            & np.isfinite(gs["pmra"])
            & np.isfinite(gs["pmdec"])
            & np.isfinite(gs["phot_g_mean_mag"])
            & np.isfinite(gs["bp_rp"])
            & np.isfinite(gs["radial_velocity"])
            & np.isfinite(gs["radial_velocity_error"])
        )
        idx = np.where(keep)[0]
        nss_cnt = 0
        veto_inner: set[int] = set()
        veto_mult: set[int] = set()

        if len(idx) > 0:
            sids_near = set(int(x) for x in gs["source_id"][idx])
            for tab in ("orb2", "acc", "nls"):
                if reg_key in manifests[tab]:
                    r_path, r_md5 = manifests[tab][reg_key]
                    p_tab = _download_and_verify_bytes(r_path, r_md5, tmp)
                    d_tab = read_parquet_columns(p_tab, ["source_id"])
                    for x in d_tab["source_id"]:
                        ix = int(x)
                        if ix in sids_near:
                            veto_inner.add(ix)
                    nss_cnt += 1
            if reg_key in manifests["mult"]:
                r_path, r_md5 = manifests["mult"][reg_key]
                p_mult = _download_and_verify_bytes(r_path, r_md5, tmp)
                d_mult = read_parquet_columns(p_mult, ["source_id", "number_of_pairs"])
                for sid, npairs in zip(d_mult["source_id"], d_mult["number_of_pairs"]):
                    if npairs is not None and not np.isnan(npairs) and int(npairs) > 1:
                        isid = int(sid)
                        if isid in sids_near:
                            veto_mult.add(isid)
                nss_cnt += 1

        sub_cols = {c: gs[c][idx] for c in GS_COLS}
        in_inner_arr = np.array([int(x) in veto_inner for x in sub_cols["source_id"]], dtype=np.bool_)
        in_mult_arr  = np.array([int(x) in veto_mult  for x in sub_cols["source_id"]], dtype=np.bool_)
        sub_cols["in_nss_inner"] = in_inner_arr
        sub_cols["in_nss_mult"]  = in_mult_arr

        return {
            "reg_key": reg_key,
            "gs_md5": gs_md5,
            "nss_files": nss_cnt,
            "n_tot": n_tot,
            "n_near": int(len(idx)),
            "cols": sub_cols,
        }


def main() -> None:
    t0 = time.time()
    print("Fetching official ESA Gaia DR4 _MD5SUM.txt manifests for 100% All-Sky run (1,788 regions)...")
    manifests = {
        "gsrv": fetch_md5_manifest("GaiaSourceWithRv"),
        "mult": fetch_md5_manifest("Non-single_stars/NssMultiplicity"),
        "orb2": fetch_md5_manifest("Non-single_stars/NssTwoBodyOrbit"),
        "acc":  fetch_md5_manifest("Non-single_stars/NssAccelerationAstro"),
        "nls":  fetch_md5_manifest("Non-single_stars/NssNonLinearSpectro"),
    }
    all_regions = sorted(manifests["gsrv"].keys())
    print(f"Streaming & MD5-verifying ALL {len(all_regions)} sky regions across 16 workers...")

    col_buffers: dict[str, list[np.ndarray]] = {c: [] for c in GS_COLS + ["in_nss_inner", "in_nss_mult"]}
    tot_stars = 0
    tot_near = 0
    tot_nss = 0
    manifest_hasher = hashlib.sha256()

    done = 0
    results_by_reg: dict[str, tuple[str, int, int]] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(extract_near_stars_from_region, rk, manifests): rk for rk in all_regions}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            tot_stars += res["n_tot"]
            tot_near += res["n_near"]
            tot_nss += res["nss_files"]
            results_by_reg[res["reg_key"]] = (res["gs_md5"], res["n_tot"], res["n_near"])
            if res["n_near"] > 0:
                for k, arr in res["cols"].items():
                    col_buffers[k].append(arr)
            if done % 150 == 0 or done == len(all_regions):
                print(
                    f"  [{done:4d}/{len(all_regions)}] elapsed={time.time()-t0:5.1f}s | "
                    f"stars_scanned={tot_stars:,} | d<=250pc_stars={tot_near:,} | nss_shards={tot_nss:,}"
                )

    for rk in sorted(results_by_reg.keys()):
        md5_v, nt, nn = results_by_reg[rk]
        manifest_hasher.update(f"{rk}:{md5_v}:{nt}:{nn}\n".encode("utf-8"))
    global_shard_merkle = manifest_hasher.hexdigest()

    # Concatenate global 100%-sky d <= 250 pc array (~1.45M stars) & sort deterministically by source_id:
    cat = {k: np.concatenate(v) for k, v in col_buffers.items()}
    order = np.argsort(cat["source_id"])
    for k in cat:
        cat[k] = cat[k][order]

    # Deduplicate just in case any source_id appeared on border:
    _, uniq_idx = np.unique(cat["source_id"], return_index=True)
    for k in cat:
        cat[k] = cat[k][uniq_idx]

    n_global = len(cat["source_id"])
    print(f"\nGlobal All-Sky d <= 250 pc unique RVS stars: {n_global:,} (building global 3D spherical cKDTree...)")

    ra_rad = np.radians(cat["ra"])
    dec_rad = np.radians(cat["dec"])
    u_xyz = np.column_stack([np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)])
    tree = cKDTree(u_xyz)
    chord_max = 2.0 * math.sin(math.radians(0.45) / 2.0)
    raw_pairs = tree.query_pairs(r=chord_max)
    print(f"Global sky pairs within 0.45 deg: {len(raw_pairs):,}")

    all_pairs: list[dict[str, Any]] = []
    for a, b in raw_pairs:
        i1, i2 = int(a), int(b)
        if cat["phot_g_mean_mag"][i2] < cat["phot_g_mean_mag"][i1]:
            i1, i2 = i2, i1

        p1, p2 = float(cat["parallax"][i1]), float(cat["parallax"][i2])
        pe1, pe2 = float(cat["parallax_error"][i1]), float(cat["parallax_error"][i2])
        p_mean = 0.5 * (p1 + p2)
        d_pc = 1000.0 / p_mean

        dot_u = float(np.clip(np.dot(u_xyz[i1], u_xyz[i2]), -1.0, 1.0))
        theta_arcsec = math.degrees(math.acos(dot_u)) * 3600.0
        s_au = theta_arcsec * d_pc
        if not (250.0 <= s_au <= 30000.0):
            continue

        dp_orb_mas = 2.0 * (s_au / 206265.0) * (p_mean ** 2) / 1000.0
        sig_dp = math.hypot(pe1, pe2)
        if abs(p1 - p2) > math.hypot(3.0 * sig_dp, dp_orb_mas) or abs(p1 - p2) / p_mean > 0.05:
            continue

        # Global all-sky 3D isolation check (zero HEALPix border effects!):
        iso_arcsec = max(5.0 * s_au, 30000.0) / d_pc
        iso_chord = 2.0 * math.sin(math.radians(min(iso_arcsec / 3600.0, 1.5)) / 2.0)
        nbrs = tree.query_ball_point(0.5 * (u_xyz[i1] + u_xyz[i2]), r=iso_chord)
        n_third = 0
        for ic in nbrs:
            if ic == i1 or ic == i2:
                continue
            pc = float(cat["parallax"][ic])
            pec = float(cat["parallax_error"][ic])
            if abs(1000.0 / pc - d_pc) < 6.0 or abs(pc - p_mean) < 4.0 * math.hypot(pec, sig_dp):
                n_third += 1

        eb1 = max(0.0, float(cat["ebpminrp"][i1])) if np.isfinite(cat["ebpminrp"][i1]) else 0.0
        eb2 = max(0.0, float(cat["ebpminrp"][i2])) if np.isfinite(cat["ebpminrp"][i2]) else 0.0
        eb = 0.5 * (eb1 + eb2)
        c1_0 = float(cat["bp_rp"][i1]) - eb
        c2_0 = float(cat["bp_rp"][i2]) - eb
        mg1_0 = float(cat["phot_g_mean_mag"][i1]) - 2.0 * eb + 5.0 * math.log10(p_mean / 100.0)
        mg2_0 = float(cat["phot_g_mean_mag"][i2]) - 2.0 * eb + 5.0 * math.log10(p_mean / 100.0)

        if (mg1_0 > 9.5 and c1_0 < 1.3) or (mg2_0 > 9.5 and c2_0 < 1.3):
            continue
        if (mg1_0 < 3.8 and c1_0 > 0.85) or (mg2_0 < 3.8 and c2_0 > 0.85):
            continue
        if not (2.2 <= mg1_0 <= 13.6 and 2.2 <= mg2_0 <= 13.8 and 0.45 <= c1_0 <= 3.05 and 0.45 <= c2_0 <= 3.05):
            continue

        dmg1 = mg1_0 - float(np.interp(c1_0, BPRP0_RIDGE_NODES, MG0_RIDGE_NODES))
        dmg2 = mg2_0 - float(np.interp(c2_0, BPRP0_RIDGE_NODES, MG0_RIDGE_NODES))
        m1 = float(np.interp(mg1_0, MG0_MASS_NODES, MSUN_NODES))
        m2 = float(np.interp(mg2_0, MG0_MASS_NODES, MSUN_NODES))
        mtot = m1 + m2

        rv1, rv2 = float(cat["radial_velocity"][i1]), float(cat["radial_velocity"][i2])
        rve1, rve2 = float(cat["radial_velocity_error"][i1]), float(cat["radial_velocity_error"][i2])
        drv_kms = abs(rv1 - rv2)
        sig_drv_kms = math.hypot(rve1, rve2)
        vc_newt_kms = VC_1AU_KMS * math.sqrt(mtot / s_au)

        if drv_kms > max(6.0, math.hypot(3.0 * vc_newt_kms, 5.0 * sig_drv_kms)):
            continue

        ea1, ed1, er1 = _sky_basis(float(cat["ra"][i1]), float(cat["dec"][i1]))
        ea2, ed2, er2 = _sky_basis(float(cat["ra"][i2]), float(cat["dec"][i2]))
        v1_3d = (K_KMS / p_mean) * (float(cat["pmra"][i1]) * ea1 + float(cat["pmdec"][i1]) * ed1) + rv1 * er1
        v2_3d = (K_KMS / p_mean) * (float(cat["pmra"][i2]) * ea2 + float(cat["pmdec"][i2]) * ed2) + rv2 * er2
        v_cm = (m1 * v1_3d + m2 * v2_3d) / mtot

        dva_raw = (K_KMS / p_mean) * (float(cat["pmra"][i2]) - float(cat["pmra"][i1]))
        dvd_raw = (K_KMS / p_mean) * (float(cat["pmdec"][i2]) - float(cat["pmdec"][i1]))
        dva_persp = float(np.dot(v_cm, ea2 - ea1))
        dvd_persp = float(np.dot(v_cm, ed2 - ed1))

        dv2d_raw_kms = math.hypot(dva_raw, dvd_raw)
        dv2d_corr_kms = math.hypot(dva_raw - dva_persp, dvd_raw - dvd_persp)
        sig_va = (K_KMS / p_mean) * math.hypot(float(cat["pmra_error"][i1]), float(cat["pmra_error"][i2]))
        sig_vd = (K_KMS / p_mean) * math.hypot(float(cat["pmdec_error"][i1]), float(cat["pmdec_error"][i2]))
        sig_v2d_kms = math.hypot(sig_va, sig_vd)

        vtilde_corr = dv2d_corr_kms / vc_newt_kms
        if vtilde_corr > 6.0:
            continue
        vtilde_debiased = math.sqrt(max(0.0, dv2d_corr_kms ** 2 - sig_v2d_kms ** 2)) / vc_newt_kms

        ipd1 = int(cat["ipd_frac_multi_peak"][i1]) if np.isfinite(cat["ipd_frac_multi_peak"][i1]) else 99
        ipd2 = int(cat["ipd_frac_multi_peak"][i2]) if np.isfinite(cat["ipd_frac_multi_peak"][i2]) else 99
        sb2_flag = (cat["rv_assumed_sb2"][i1] == 1) or (cat["rv_assumed_sb2"][i2] == 1)
        fdl1 = float(cat["fraction_double_lined"][i1]) if np.isfinite(cat["fraction_double_lined"][i1]) else 0.0
        fdl2 = float(cat["fraction_double_lined"][i2]) if np.isfinite(cat["fraction_double_lined"][i2]) else 0.0
        rvgof1 = float(cat["rv_renormalised_gof"][i1]) if np.isfinite(cat["rv_renormalised_gof"][i1]) else 0.0
        rvgof2 = float(cat["rv_renormalised_gof"][i2]) if np.isfinite(cat["rv_renormalised_gof"][i2]) else 0.0

        all_pairs.append({
            "source_id_1": int(cat["source_id"][i1]),
            "source_id_2": int(cat["source_id"][i2]),
            "ra_deg": round(float(cat["ra"][i1]), 6),
            "dec_deg": round(float(cat["dec"][i1]), 6),
            "gal_b_deg": round(_galactic_lat_deg(float(cat["ra"][i1]), float(cat["dec"][i1])), 3),
            "plx_mean_mas": round(p_mean, 5),
            "plx_snr_min": round(min(float(cat["parallax_over_error"][i1]), float(cat["parallax_over_error"][i2])), 2),
            "s_au": round(s_au, 2),
            "m1_msun": round(m1, 4),
            "m2_msun": round(m2, 4),
            "mtot_msun": round(mtot, 4),
            "c1_0": round(c1_0, 4),
            "c2_0": round(c2_0, 4),
            "dmg1_ms": round(dmg1, 4),
            "dmg2_ms": round(dmg2, 4),
            "ruwe_max": round(max(float(cat["ruwe"][i1]), float(cat["ruwe"][i2])), 4),
            "ipd_max": max(ipd1, ipd2),
            "in_nss_inner": bool(cat["in_nss_inner"][i1] or cat["in_nss_inner"][i2]),
            "in_nss_mult": bool(cat["in_nss_mult"][i1] or cat["in_nss_mult"][i2]),
            "sb2_or_fdl": bool(sb2_flag or max(fdl1, fdl2) > 0.05 or max(rvgof1, rvgof2) > 3.0),
            "n_third_iso": n_third,
            "drv_kms": round(drv_kms, 4),
            "sig_drv_kms": round(sig_drv_kms, 4),
            "vc_newt_kms": round(vc_newt_kms, 5),
            "sig_v2d_over_vc": round(sig_v2d_kms / vc_newt_kms, 5),
            "vtilde_corr": round(vtilde_corr, 5),
            "vtilde_debiased": round(vtilde_debiased, 5),
            "vtilde_raw_nopersp": round(dv2d_raw_kms / vc_newt_kms, 5),
        })

    # Shifted-sky all-sky chance-alignment null test (+2.0 deg in RA/cos(dec)):
    ra_sh = np.radians((cat["ra"] + 2.0 / np.maximum(np.cos(dec_rad), 0.2)) % 360.0)
    u_sh = np.column_stack([np.cos(dec_rad) * np.cos(ra_sh), np.cos(dec_rad) * np.sin(ra_sh), np.sin(dec_rad)])
    false_matches = tree.query_ball_tree(cKDTree(u_sh), r=chord_max)
    n_false_clean = 0
    for a_i, blist in enumerate(false_matches):
        for b_i in blist:
            if a_i == b_i:
                continue
            p1, p2 = float(cat["parallax"][a_i]), float(cat["parallax"][b_i])
            p_mean = 0.5 * (p1 + p2)
            if p_mean < 5.0:
                continue
            d_pc = 1000.0 / p_mean
            dot_u = float(np.clip(np.dot(u_xyz[a_i], u_sh[b_i]), -1.0, 1.0))
            s_au = math.degrees(math.acos(dot_u)) * 3600.0 * d_pc
            if not (400.0 <= s_au <= 25000.0):
                continue
            sig_dp = math.hypot(float(cat["parallax_error"][a_i]), float(cat["parallax_error"][b_i]))
            dp_orb_mas = 2.0 * (s_au / 206265.0) * (p_mean ** 2) / 1000.0
            if abs(p1 - p2) > math.hypot(3.0 * sig_dp, dp_orb_mas):
                continue
            rv1, rv2 = float(cat["radial_velocity"][a_i]), float(cat["radial_velocity"][b_i])
            sig_drv = math.hypot(float(cat["radial_velocity_error"][a_i]), float(cat["radial_velocity_error"][b_i]))
            if abs(rv1 - rv2) <= math.hypot(1.0, 3.0 * sig_drv):
                dva = (K_KMS / p_mean) * (float(cat["pmra"][b_i]) - float(cat["pmra"][a_i]))
                dvd = (K_KMS / p_mean) * (float(cat["pmdec"][b_i]) - float(cat["pmdec"][a_i]))
                if math.hypot(dva, dvd) < 2.5 * VC_1AU_KMS * math.sqrt(1.5 / s_au):
                    n_false_clean += 1

    all_pairs.sort(key=lambda x: (x["source_id_1"], x["source_id_2"]))
    csv_all = OUT_DIR / "gaia_dr4_full_1788shards_allsky_wide_binaries.csv"
    with csv_all.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_pairs[0].keys()))
        writer.writeheader()
        writer.writerows(all_pairs)

    def select_cut(ruwe_lim: float, sig_drv_lim: float, d_max_pc: float = 200.0, ms_lo: float = -0.38, ms_hi: float = 0.55, fgk_only: bool = False):
        plx_min = 1000.0 / d_max_pc
        out = []
        for p in all_pairs:
            if p["plx_mean_mas"] < plx_min or p["plx_snr_min"] < 30.0:
                continue
            if p["ruwe_max"] >= ruwe_lim or p["ipd_max"] != 0:
                continue
            if p["in_nss_inner"] or p["in_nss_mult"] or p["sb2_or_fdl"] or p["n_third_iso"] > 0:
                continue
            if not (ms_lo <= p["dmg1_ms"] <= ms_hi and ms_lo <= p["dmg2_ms"] <= ms_hi):
                continue
            if fgk_only and not (0.60 <= p["c1_0"] <= 1.85 and 0.60 <= p["c2_0"] <= 1.85):
                continue
            if p["sig_v2d_over_vc"] >= 0.08 or p["sig_drv_kms"] >= sig_drv_lim:
                continue
            if p["drv_kms"] <= math.hypot(2.0 * p["vc_newt_kms"], 3.0 * p["sig_drv_kms"]):
                out.append(p)
        return out

    cut_perm = [
        p for p in all_pairs
        if p["plx_mean_mas"] >= 5.0 and p["plx_snr_min"] >= 25.0
        and p["ruwe_max"] < 1.40 and p["sig_v2d_over_vc"] < 0.12
    ]
    c_all_rvs   = select_cut(1.15, 3.0)
    c_rv1p5     = select_cut(1.15, 1.5)
    c_rv1p0     = select_cut(1.15, 1.0)
    c_rv0p6     = select_cut(1.15, 0.60)
    c_ruwe1p08  = select_cut(1.08, 1.5)
    c_d150      = select_cut(1.12, 1.5, d_max_pc=150.0)
    c_fgk       = select_cut(1.15, 1.5, fgk_only=True)
    c_north     = [p for p in c_rv1p5 if p["gal_b_deg"] >= 0.0]
    c_south     = [p for p in c_rv1p5 if p["gal_b_deg"] < 0.0]

    summary = {
        "metadata": {
            "release": "ESA Gaia Data Release 4 (2 December 2026) — 100% ALL-SKY COMPLETE",
            "n_sky_regions": len(all_regions),
            "sky_fraction": 1.0,
            "md5_verified_parquet_files": len(all_regions) + tot_nss,
            "global_1788shard_md5_merkle_sha256": global_shard_merkle,
            "total_rvs_stars_scanned": tot_stars,
            "unique_solar_neighborhood_d250pc_stars": n_global,
            "candidate_wide_binaries_extracted": len(all_pairs),
            "shifted_ra_allsky_false_pairs": n_false_clean,
            "chance_alignment_rate_on_clean_sample": round(n_false_clean / max(len(c_all_rvs), 1), 6),
            "csv_sha256": hashlib.sha256(csv_all.read_bytes()).hexdigest(),
            "wall_seconds": round(time.time() - t0, 2),
        },
        "cut0_permissive_no_veto": analyze_sample(cut_perm, "Cut 0: Permissive (RUWE < 1.40, No NSS/CMD/Iso Veto)", vt_cap=2.5),
        "cut1_all_clean_rvs_sig3p0_vt2p5": analyze_sample(c_all_rvs, "Cut 1A: All-Sky Clean (RUWE<1.15 + 4xNSS + CMD + Iso, sig_RV<3.0 km/s, vt<=2.5)", vt_cap=2.5),
        "cut1_all_clean_rvs_sig3p0_vt1p8": analyze_sample(c_all_rvs, "Cut 1A-bound: All-Sky Clean (sig_RV<3.0 km/s, strict bound vt<=1.8)", vt_cap=1.8),
        "cut2_clean_rvs_sig1p5_vt2p5": analyze_sample(c_rv1p5, "Cut 1B: All-Sky Clean (RUWE<1.15 + 4xNSS + CMD + Iso, sig_RV<1.5 km/s, vt<=2.5)", vt_cap=2.5),
        "cut2_clean_rvs_sig1p5_vt1p8": analyze_sample(c_rv1p5, "Cut 1B-bound: All-Sky Clean (sig_RV<1.5 km/s, strict bound vt<=1.8)", vt_cap=1.8),
        "cut3_clean_rvs_sig1p0_vt2p5": analyze_sample(c_rv1p0, "Cut 1C: All-Sky Clean (sig_RV<1.0 km/s, vt<=2.5)", vt_cap=2.5),
        "cut4_highprec_rvs_sig0p6_vt2p5": analyze_sample(c_rv0p6, "Cut 1D: High-Precision RVS Bright Clean (sig_RV<0.60 km/s, vt<=2.5)", vt_cap=2.5),
        "cut5_ultrastrict_ruwe1p08_vt2p5": analyze_sample(c_ruwe1p08, "Cut 2: Ultra-Strict RUWE < 1.08 + 4xNSS + CMD + Iso (sig_RV<1.5 km/s)", vt_cap=2.5),
        "cut6_d150pc_volume_vt2p5": analyze_sample(c_d150, "Cut 3: Inner 150 pc Volume-Clean (RUWE<1.12, sig_RV<1.5 km/s)", vt_cap=2.5),
        "cut7_fgk_color_matched_vt2p5": analyze_sample(c_fgk, "Cut 4: FGK Color-Matched (0.60 <= BP-RP <= 1.85, sig_RV<1.5 km/s)", vt_cap=2.5),
        "hemisphere_north": analyze_sample(c_north, "North Galactic Hemisphere (b >= 0, Cut 1B)", vt_cap=2.5),
        "hemisphere_south": analyze_sample(c_south, "South Galactic Hemisphere (b < 0, Cut 1B)", vt_cap=2.5),
    }

    out_json = OUT_DIR / "gaia_dr4_full_1788shards_allsky_confrontation.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 96)
    print("100% ALL-SKY GAIA DR4 WIDE-BINARY CONFRONTATION COMPLETE")
    print("=" * 96)
    print(json.dumps(summary["metadata"], indent=2))
    for k, blk in summary.items():
        if k == "metadata":
            continue
        print(f"\n--- {blk['label']} | N_tot={blk.get('n_total_pairs')}, N_in={blk.get('n_inner_0p4_2p0_kAU')} ---")
        print("  10-20 kAU:", blk.get("combined_10_to_20_kAU_band"))
        for b in blk.get("bins", []):
            if "vhat_normalized" in b:
                print(
                    f"    {b['bin']:22s} | N={b['n_pairs']:4d} | <M>={b['mean_Mtot_Msun']:.2f} | "
                    f"vhat={b['vhat_normalized']:.4f} +- {b['sigma_boot']:.4f} | "
                    f"z_Newt(1.00)={b['pull_vs_Newton_1p000_sigma']:+.2f}s | z_SPSFT(1.111)={b['pull_vs_SPSFT_1p111_sigma']:+.2f}s"
                )


if __name__ == "__main__":
    main()
