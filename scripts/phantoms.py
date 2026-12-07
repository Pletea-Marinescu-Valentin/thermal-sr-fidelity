"""Known-outcome validation of the hot-region metrics (reviewer requests R1.3, R2.3).

Two experiments on FLIR ADAS v2 test frames, both with synthetic hot targets of
known diameter and contrast inserted into real reference frames.

Part A, metric checks (no model). Predictions are constructed so that the
correct value of each metric is known exactly:
  * M0   prediction = reference + 0.5 K bias             -> RMSE = bias = 0.5 K
  * M1   target peak raised by 2 K in the prediction     -> peak error = 2 K
  * M2   target present in prediction only, absent from the reference and the
         input                                          -> one invented region
  * M2   target present in reference only (erased)      -> one missed region
  * M3   five targets of distinct temperature, hottest two swapped
                                                          -> rho_s = 0.9
  * M5   edges scaled in contrast by g = 0.5             -> gradient ratio 0.5
The response of M2 is reported against target diameter, so its detection
limit (set by the 20 px minimum area) is measured rather than assumed.

Part B, reconstruction methods on targets. Each frame receives targets of one
contrast c in {5, 10, 20} K and diameters 2-24 px, placed on flat background
near the frame median; the frame is degraded and reconstructed by every
method. Per target: peak recovery (reconstructed / reference contrast, the
slit-response function of the SR stage) and detection under the protocol rule
at delta = c / 2, swept over the minimum area and the matching overlap.

Run: .venv/Scripts/python.exe scripts/phantoms.py [--frames 100]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsrf.data.degradation import degrade, imresize_bicubic  # noqa: E402
from tsrf.data.radiometry import TLINEAR_K_PER_COUNT  # noqa: E402
from tsrf.eval.runner import load_scaler, load_splits  # noqa: E402
from tsrf.metrics.hotspot import (  # noqa: E402
    _component_masks, hallucination_metrics, hotspot_preservation,
    match_components,
)
from tsrf.metrics.thermal import (  # noqa: E402
    gradient_fidelity, radiometric_error, thermal_ordering,
)

SPLIT_DIR = Path("data/adas/images_thermal_val/analyticsData")
RESULTS = Path("results")
ALPHA = TLINEAR_K_PER_COUNT
DIAMETERS = (2, 3, 4, 5, 6, 8, 12, 16, 24)
CONTRASTS = (5.0, 10.0, 20.0)
MIN_AREAS = (10, 20, 40)
IOU_TAUS = (0.05, 0.1, 0.3)


def disk(shape, cy, cx, diameter, blur=0.5):
    """Antialiased disk of unit height, softened by a 0.5 px optical blur."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    prof = np.clip(diameter / 2.0 + 0.5 - r, 0.0, 1.0)
    return gaussian_filter(prof, blur) if blur > 0 else prof


def place(t_k, diameters, rng, margin=40, spacing=60):
    """Centres on flat background within 1 K of the median, mutually apart."""
    med = np.median(t_k)
    sd = np.sqrt(np.maximum(uniform_filter(t_k ** 2, 15) - uniform_filter(t_k, 15) ** 2, 0))
    ok = (np.abs(uniform_filter(t_k, 31) - med) < 1.0) & (sd < np.percentile(sd, 50))
    # keep every target clear of existing warm structure, so that it can neither
    # merge with nor be matched to a natural hot region
    warm = maximum_filter((t_k >= med + 2.0).astype(np.uint8), size=41) > 0
    ok &= ~warm
    ok[:margin], ok[-margin:], ok[:, :margin], ok[:, -margin:] = False, False, False, False
    cand = np.argwhere(ok)
    rng.shuffle(cand)
    out = []
    for y, x in cand:
        if all(np.hypot(y - a, x - b) > spacing for a, b, _ in out):
            out.append((int(y), int(x), diameters[len(out)]))
            if len(out) == len(diameters):
                break
    return out


def load_frames(n):
    names = load_splits()["test"]
    step = max(1, len(names) // n)
    for nm in names[::step][:n]:
        yield nm, np.array(Image.open(SPLIT_DIR / nm), dtype=np.float64) * ALPHA


# ----------------------------------------------------------------- part A

def part_a(frames, rng):
    out = {"m0_rmse": [], "m0_bias": [], "m1_peak": [], "m3_rho": [],
           "m5_ratio": [], "m5_cos": [],
           "m2_invented": {d: [] for d in DIAMETERS},
           "m2_missed": {d: [] for d in DIAMETERS}}
    for _, t in frames:
        r = radiometric_error(t + 0.5, t)
        out["m0_rmse"].append(r["rmse_k"]); out["m0_bias"].append(r["bias_k"])

        g = gradient_fidelity(np.median(t) + 0.5 * (t - np.median(t)), t)
        out["m5_ratio"].append(g["gradient_ratio"]); out["m5_cos"].append(g["orientation_cosine"])

        spots = place(t, DIAMETERS, rng)
        if len(spots) < 5:
            continue
        c, delta = 10.0, 5.0
        # M2 invented / missed, one target at a time so each count is attributable
        lr_up = imresize_bicubic(degrade(t / ALPHA, scale=4, preset="classic"), 4) * ALPHA
        for y, x, d in spots:
            tgt = c * disk(t.shape, y, x, d)
            h = hallucination_metrics(t + tgt, t, lr_up, delta_k=delta)
            base = hallucination_metrics(t, t, lr_up, delta_k=delta)
            out["m2_invented"][d].append(h["n_hallucinated"] - base["n_hallucinated"])
            ref = t + tgt
            lr_ref = imresize_bicubic(degrade(ref / ALPHA, scale=4, preset="classic"), 4) * ALPHA
            m = hallucination_metrics(t, ref, lr_ref, delta_k=delta)
            m0 = hallucination_metrics(ref, ref, lr_ref, delta_k=delta)
            out["m2_missed"][d].append(m["n_missed"] - m0["n_missed"])

        # M1 peak error and M3 ordering on five large targets of distinct heat
        # natural hot regions would compete with the targets for the maximum and
        # the ranking, so these two checks use the frame's median level plus
        # NETD-level noise as background: the expected value is then exact
        big = spots[:5]
        heats = [30.0, 26.0, 22.0, 18.0, 14.0]
        bgf = np.median(t) + rng.normal(0.0, 0.05, t.shape)
        ref = bgf.copy()
        for (y, x, _), hgt in zip(big, heats):
            ref = ref + hgt * disk(t.shape, y, x, 16)
        pred = ref + 2.0 * disk(t.shape, big[0][0], big[0][1], 16)
        out["m1_peak"].append(hotspot_preservation(pred, ref, delta_k=10.0)
                              ["peak_error_on_gt_support_k"])
        swap = bgf.copy()
        for (y, x, _), hgt in zip(big, [heats[1], heats[0], *heats[2:]]):
            swap = swap + hgt * disk(t.shape, y, x, 16)
        out["m3_rho"].append(thermal_ordering(swap, ref, delta_k=10.0)["spearman_rho"])
    return out


# ----------------------------------------------------------------- part B

def methods():
    import torch  # noqa: F401
    from tsrf.eval import load_checkpoint, torch_upsampler
    from tsrf.models import build_model
    from tsrf.models.registry import MODEL_SPECS
    scaler = load_scaler()
    out = {"bicubic": lambda lr: imresize_bicubic(lr, 4)}
    for name, spec in MODEL_SPECS.items():
        net = build_model(spec["builder"], scale=4, **spec["kwargs"])
        net, _, _ = load_checkpoint(net, Path(spec["run"]) / spec["checkpoint"])
        out[name] = torch_upsampler(net, scaler)
    return out


BLURS = (0.5, 1.0)


def part_b(frames, rng, models):
    recs = []
    for i, (nm, t) in enumerate(frames):
      c = CONTRASTS[i % len(CONTRASTS)]
      spots = place(t, DIAMETERS, rng)
      for blur in BLURS:
        ref = t.copy()
        for y, x, d in spots:
            ref = ref + c * disk(t.shape, y, x, d, blur=blur)
        lr = degrade(ref / ALPHA, scale=4, preset="classic")
        delta = c / 2.0
        thr = np.median(ref) + delta
        for mname, f in models.items():
            sr = np.asarray(f(lr), dtype=np.float64) * ALPHA
            for y, x, d in spots:
                win = (slice(y - 30, y + 31), slice(x - 30, x + 31))
                core = disk(t.shape, y, x, d + 4, blur=0)[win] > 0.5
                ring = (disk(t.shape, y, x, d + 16, blur=0)[win] > 0.5) & ~(
                    disk(t.shape, y, x, d + 8, blur=0)[win] > 0.5)
                bg = np.median(t[win][ring])
                rec = {"frame": nm, "method": mname, "contrast_k": c, "diameter_px": d,
                       "blur_px": blur,
                       "ref_peak_k": float(ref[win][core].max() - bg),
                       "sr_peak_k": float(sr[win][core].max() - bg)}
                for ma in MIN_AREAS:
                    gc = _component_masks(ref[win], thr, ma)
                    pc = _component_masks(sr[win], thr, ma)
                    hit = [k for k, m in enumerate(gc) if m[30, 30]]
                    for tau in IOU_TAUS:
                        if not hit:
                            rec[f"det_a{ma}_t{tau}"] = None
                            continue
                        matches, _, _ = match_components(pc, gc, tau)
                        rec[f"det_a{ma}_t{tau}"] = int(any(j == hit[0] for _, j, _ in matches))
                recs.append(rec)
        print(f"  part B {i + 1} frames, contrast {c:g} K", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100)
    args = ap.parse_args()
    rng = np.random.default_rng(1337)

    a = part_a(list(load_frames(args.frames)), rng)
    summ = {k: (float(np.nanmean(v)) if isinstance(v, list) else
                {str(d): float(np.mean(x)) if x else None for d, x in v.items()})
            for k, v in a.items()}
    print(json.dumps(summ, indent=1))

    recs = part_b(list(load_frames(args.frames)), np.random.default_rng(1337), methods())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "phantoms.json").write_text(json.dumps(
        {"part_a": summ, "part_a_n": {k: len(v) for k, v in a.items() if isinstance(v, list)},
         "part_b": recs}))
    print("wrote results/phantoms.json")


if __name__ == "__main__":
    main()
