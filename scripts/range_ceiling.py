"""Effect of the normalization ceiling on criterion C3 (peak error on the hot support).

The radiometric scaler is fitted on the training split and ends at 100 degC
(configs/scaler.json); every network output is clamped to it, whereas bicubic
interpolation is not. On test frames whose reference exceeds the ceiling a
network therefore cannot reproduce the peak. This script splits the C3 frame
differences (method minus bicubic) into frames below and above the ceiling, at
x4 and x2, and writes results/range_ceiling.json. The reference peak of every
frame is stored as well, so the script reruns without the dataset.

Run: .venv/Scripts/python.exe scripts/range_ceiling.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsrf.data.radiometry import raw_to_kelvin  # noqa: E402

RESULTS = Path("results")
FRAMES = Path("data/adas/images_thermal_val/analyticsData")
KEY = "m1_d10_peak_error_on_gt_support_k"
TRACKS = {"x4": ("", ["rrdb", "esrgan"]), "x2": ("x2_", ["rrdb", "esrgan"])}


def per_frame(prefix, method):
    d = json.loads((RESULTS / f"{prefix}{method}_classic_per_frame.json").read_text())
    return d["names"], np.array([r.get(KEY, np.nan) for r in d["records"]], dtype=float)


def main():
    cfg = json.loads(Path("configs/scaler.json").read_text())
    ceiling = float(raw_to_kelvin(np.array([cfg["raw_max"]], dtype=float))[0])
    names, _ = per_frame("", "bicubic")
    out_path = RESULTS / "range_ceiling.json"
    if FRAMES.exists():
        peak = np.array([raw_to_kelvin(np.array(Image.open(FRAMES / n), dtype=float)).max()
                         for n in names])
    else:   # no dataset: reuse the reference peaks stored by an earlier run
        cached = json.loads(out_path.read_text())
        assert cached["names"] == names, "cached reference peaks are for other frames"
        peak = np.array(cached["ref_peak_k"], dtype=float)
        print("dataset absent: using the reference peaks in results/range_ceiling.json")
    above = peak > ceiling
    out = {"ceiling_k": ceiling, "n_frames": len(names), "n_above": int(above.sum()),
           "share_above": float(above.mean())}
    for track, (prefix, methods) in TRACKS.items():
        n_b, base = per_frame(prefix, "bicubic")
        assert n_b == names, f"{track}: frame order differs"
        for m in methods:
            n_m, val = per_frame(prefix, m)
            assert n_m == names, f"{track} {m}: frame order differs"
            d = val - base
            ok = np.isfinite(d)
            out[f"{track}_{m}"] = {
                "c3_mean_all": float(d[ok].mean()),
                "c3_mean_below": float(d[ok & ~above].mean()),
                "c3_mean_above": float(d[ok & above].mean()),
                "n_above_scored": int((ok & above).sum()),
            }
            print(track, m, {k: round(v, 3) for k, v in out[f"{track}_{m}"].items()})
    out["names"], out["ref_peak_k"] = names, peak.tolist()
    out_path.write_text(json.dumps(out, indent=1))
    print(f"ceiling {ceiling:.2f} K; {out['n_above']} of {out['n_frames']} frames above it")
    print("wrote results/range_ceiling.json")


if __name__ == "__main__":
    main()
