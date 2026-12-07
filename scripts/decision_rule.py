"""Acceptance decision for an SR stage (reviewer request R1.1).

The protocol turns its metrics into a conformity decision in the sense of
JCGM 106: each criterion compares the stage under test with the reference
processing it would replace (bicubic interpolation of the same input), with a
tolerance stated before the comparison and guarded acceptance, i.e. a
criterion passes only if the whole 95 % cluster-bootstrap interval of the
paired difference lies inside the tolerance. The decision is non-compensatory:
the stage is admissible only if every criterion passes, and LPIPS, M4 and M6
are reported but never enter it, because they can be satisfied by fabrication.

Criteria and default tolerances (application requirements may replace them):
  C1  radiometric error   M0 RMSE increase over bicubic        <= NETD
  C2  hot-region geometry M1 IoU loss with respect to bicubic   <= 0.01
  C3  peak temperature    M1 peak-error increase over bicubic   <= NETD
  C4  invented regions    M2 invented regions per frame         <= 0.01
  C5  ordering            M3 rho_s loss with respect to bicubic <= 0.01
  C6  fabricated texture  unsupported amplitude added over bicubic, in kelvin,
                          sqrt(E[f^2] - E[f_bic^2]) with f = a sqrt(1-r^2) sigma_hp,
                          the standard deviation of the part of the emitted
                          fine texture that is uncorrelated with the measured
                          one                                    <= NETD

C6 compares an added, independent field with the sensor's own temporal noise:
variation below NETD cannot be told apart from noise by the instrument
itself, variation above it is visible as thermal structure.

Run: .venv/Scripts/python.exe scripts/decision_rule.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsrf.stats.bootstrap import cluster_bootstrap_ci  # noqa: E402

RESULTS = Path("results")
NETD_K = 0.050
TOL = {"C1": NETD_K, "C2": 0.01, "C3": NETD_K, "C4": 0.01, "C5": 0.01, "C6": NETD_K}

TRACKS = {
    "adas": ("", ["edsr_lite", "rrdb", "swinir_lite", "esrgan", "edsr_tex2_x4",
                  "edsr_tex_x4", "rrdb_l1cont", "rrdb_l1perc", "rrdb_l1gan",
                  "diffusion"]),
    "flame3": ("f3_", ["edsr_lite", "rrdb", "swinir_lite", "esrgan", "edsr_tex2_x4",
                       "edsr_tex_x4", "rrdb_l1cont", "rrdb_l1perc", "rrdb_l1gan",
                       "diffusion"]),
    # within-camera control: the XT709 validation plot (10-frame blocks)
    "f3wc": ("f3wc_", ["edsr_lite", "rrdb", "swinir_lite", "esrgan", "rrdb_l1cont",
                       "rrdb_l1perc", "rrdb_l1gan"]),
    # scale factor x2 on FLIR ADAS v2 (same test frames as the x4 track)
    "x2": ("x2_", ["rrdb", "esrgan"]),
}

#: sigma_h is the high-pass amplitude of the reference frame on its flat cold
#: set: it depends on the HR frame only, so the x2 track reuses the x4 bounds.
BOUNDS_PREFIX = {"x2_": ""}


def per_frame(prefix, method):
    for name in (f"{prefix}{method}_classic_per_frame.json",
                 f"{prefix}{method}_per_frame.json"):
        p = RESULTS / name
        if p.exists():
            d = json.loads(p.read_text())
            clusters = d.get("clusters") or d.get("videos")
            return d["names"], clusters, d["records"]
    return None


def basename(name):
    return name.replace("\\", "/").split("/")[-1]


def col(records, key):
    return np.array([r.get(key, np.nan) for r in records], dtype=float)


def evaluate(prefix, method, base, sigma):
    got = per_frame(prefix, method)
    if got is None:
        return None
    names, clusters, rec = got
    if names != base[0]:
        raise SystemExit(f"{prefix}{method}: frame list differs from bicubic")
    b = base[2]
    if prefix == "f3_":
        from tsrf.data.flame3 import bootstrap_cluster
        clusters = [bootstrap_cluster(n) for n in names]

    def f(r):
        a, c = col(r, "m7_flat_hf_amp_ratio"), col(r, "m7_flat_hf_corr")
        return a * np.sqrt(np.clip(1 - c ** 2, 0, None)) * sigma

    diffs = {
        "C1": col(rec, "m0_rmse_k") - col(b, "m0_rmse_k"),
        "C2": col(b, "m1_d10_mask_iou") - col(rec, "m1_d10_mask_iou"),
        "C3": col(rec, "m1_d10_peak_error_on_gt_support_k")
              - col(b, "m1_d10_peak_error_on_gt_support_k"),
        "C4": col(rec, "m2_d10_n_hallucinated"),
        "C5": col(b, "m3_spearman_rho") - col(rec, "m3_spearman_rho"),
        "C6": f(rec) ** 2 - f(b) ** 2,
    }
    out = {}
    for k, v in diffs.items():
        ci = cluster_bootstrap_ci(v, clusters, n_boot=2000)
        if k == "C6":   # report the added amplitude itself, in kelvin
            ci = {**ci, **{q: float(np.sign(ci[q]) * np.sqrt(abs(ci[q])))
                           for q in ("mean", "lo", "hi")}}
        out[k] = {**ci, "tol": TOL[k], "pass": bool(ci["hi"] <= TOL[k])}
    out["admissible"] = all(out[k]["pass"] for k in TOL)
    return out


def main():
    report = {"netd_k": NETD_K, "tolerances": TOL}
    for track, (prefix, methods) in TRACKS.items():
        base = per_frame(prefix, "bicubic")
        # m7_bounds.py walks the frames in its own order (on FLAME 3 it is not
        # the evaluation order), so sigma_h is joined by frame name, never by
        # position.
        bounds = BOUNDS_PREFIX.get(prefix, prefix)
        pf = json.loads((RESULTS / f"{bounds}m7_bounds.json").read_text())["per_frame"]
        by_name = {basename(n): s for n, s in zip(pf["name"], pf["sigma_hp_k"])}
        missing = [n for n in base[0] if basename(n) not in by_name]
        if missing:
            raise SystemExit(f"{track}: {len(missing)} frames lack sigma_h in m7_bounds")
        sigma = np.array([by_name[basename(n)] for n in base[0]], dtype=float)
        report[track] = {}
        for m in methods:
            r = evaluate(prefix, m, base, sigma)
            if r is None:
                continue
            report[track][m] = r
            fails = [k for k in TOL if not r[k]["pass"]]
            print(f"{track:7s} {m:14s} {'ADMISSIBLE' if r['admissible'] else 'rejected':10s} "
                  f"fails {','.join(fails) or '-':12s} "
                  + "  ".join(f"{k} {r[k]['mean']:+.4f}[{r[k]['hi']:+.4f}]" for k in TOL))
    (RESULTS / "decision.json").write_text(json.dumps(report, indent=1))
    print("wrote results/decision.json")


if __name__ == "__main__":
    main()
