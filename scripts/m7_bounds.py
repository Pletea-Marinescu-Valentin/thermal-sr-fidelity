"""Reference points for reading M7 per sampling unit (reviewer requests R1.4, R2.4, R2.5).

A correlation r between emitted and measured fine texture is only interpretable
against what the input could support and against how repeatable the measured
texture itself is. This script computes, for every test frame:

Linear baseline (r*, a*)
    The linear minimum-mean-square-error (Wiener) predictor of the reference
    high-pass residual h(T_ref) from a (2R+1)^2 neighbourhood of the high-pass
    of the upsampled input,  k* = argmin_k  sum_F (h(T_ref) - k * h(T_lr))^2,
    obtained in closed form from the normal equations accumulated over the flat
    cold sets F of all test frames. The kernel is fitted on the frames it is
    scored on, which favours the baseline. It is a baseline, not an upper bound:
    a nonlinear reconstruction can exceed it.

Repeatability ceiling r_rep
    If the same scene were recorded twice, each capture carrying independent
    temporal noise of standard deviation NETD, the texture of the two captures
    would correlate at  r_rep = 1 - var(h(n)) / var(h(T_ref)),  with
    var(h(n)) = NETD^2 (1 - 1/w^2) for white noise and a w x w box high-pass.
    No reconstruction can be expected to agree with a reference capture better
    than a second capture of the same scene does.

Misregistration sensitivity
    r between h(T_ref) and h of the same reference shifted by d pixels (exact
    band-limited Fourier shift), and the RMSE that the shift alone produces:
    what a registration error of d pixels would cost M7 and M0 in a protocol
    applied to separately acquired image pairs.

Run: .venv/Scripts/python.exe scripts/m7_bounds.py --dataset adas|flame3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m7_ceiling import frame_source, high_pass, neighbourhood  # noqa: E402
from tsrf.data.degradation import imresize_bicubic  # noqa: E402
from tsrf.metrics.fractal import FLAT_WINDOW, flat_cold_mask  # noqa: E402

RESULTS = Path("results")
NETD_K = 0.050          # Tau 2 and DJI M30T specification, <= 50 mK at f/1.0
SHIFTS_PX = (0.1, 0.25, 0.5, 1.0)
RADIUS = 2


def fourier_shift(x, dx, pad=16):
    """Exact band-limited translation by dx pixels along both axes / sqrt(2)."""
    xp = np.pad(x, pad, mode="reflect")
    fy = np.fft.fftfreq(xp.shape[0])[:, None]
    fx = np.fft.fftfreq(xp.shape[1])[None, :]
    d = dx / np.sqrt(2.0)
    phase = np.exp(-2j * np.pi * (fy * d + fx * d))
    out = np.real(np.fft.ifft2(np.fft.fft2(xp) * phase))
    return out[pad:-pad, pad:-pad]


def corr(a, b):
    if a.size < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adas", choices=("adas", "flame3", "f3val"))
    ap.add_argument("--frames", type=int, default=100_000)
    args = ap.parse_args()

    source = frame_source(args.dataset, args.frames)
    print(f"{len(source)} frames, {args.dataset}", flush=True)
    p = (2 * RADIUS + 1) ** 2

    xtx, xty = np.zeros((p, p)), np.zeros(p)
    for i, (_, load) in enumerate(source, 1):
        gt, lr = load()
        up = imresize_bicubic(lr, 4.0) if lr.shape != gt.shape else lr
        mask = flat_cold_mask(gt)
        if mask.any():
            x = neighbourhood(high_pass(up), RADIUS)[mask]
            xtx += x.T @ x
            xty += x.T @ high_pass(gt)[mask]
        if i % 200 == 0:
            print(f"  fit {i}/{len(source)}", flush=True)
    coef = np.linalg.solve(xtx + 1e-6 * np.eye(p), xty)

    var_noise_hp = NETD_K ** 2 * (1.0 - 1.0 / FLAT_WINDOW ** 2)
    rec = {k: [] for k in ("name", "r_lin", "a_lin", "sigma_hp_k", "r_rep",
                           *[f"r_shift_{d}" for d in SHIFTS_PX],
                           *[f"rmse_shift_{d}" for d in SHIFTS_PX])}
    for i, (name, load) in enumerate(source, 1):
        gt, lr = load()
        up = imresize_bicubic(lr, 4.0) if lr.shape != gt.shape else lr
        mask = flat_cold_mask(gt)
        hg = high_pass(gt)
        truth = hg[mask]
        pred = neighbourhood(high_pass(up), RADIUS)[mask] @ coef
        s = float(truth.std()) if truth.size > 1 else float("nan")
        rec["name"].append(name)
        rec["r_lin"].append(corr(truth, pred))
        rec["a_lin"].append(float(pred.std() / s) if s > 1e-9 else float("nan"))
        rec["sigma_hp_k"].append(s)
        rec["r_rep"].append(float(1.0 - var_noise_hp / s ** 2) if s > 1e-9
                            else float("nan"))
        for d in SHIFTS_PX:
            sh = fourier_shift(gt, d)
            rec[f"r_shift_{d}"].append(corr(truth, high_pass(sh)[mask]))
            rec[f"rmse_shift_{d}"].append(float(np.sqrt(np.mean((sh - gt) ** 2))))
        if i % 200 == 0:
            print(f"  score {i}/{len(source)}", flush=True)

    def summary(key):
        v = np.asarray(rec[key], dtype=float)
        v = v[np.isfinite(v)]
        return {"mean": float(v.mean()), "median": float(np.median(v)),
                "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                "n": int(v.size)}

    out = {"dataset": args.dataset, "radius": RADIUS, "window": FLAT_WINDOW,
           "netd_k": NETD_K, "kernel": coef.tolist(),
           "summary": {k: summary(k) for k in rec if k != "name"},
           "per_frame": rec}
    prefix = {"adas": "", "flame3": "f3_", "f3val": "f3wc_"}[args.dataset]
    path = RESULTS / f"{prefix}m7_bounds.json"
    path.write_text(json.dumps(out))
    for k, v in out["summary"].items():
        print(f"  {k:16s} mean {v['mean']:.4f}  median {v['median']:.4f}  "
              f"[{v['p5']:.4f}, {v['p95']:.4f}]")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
