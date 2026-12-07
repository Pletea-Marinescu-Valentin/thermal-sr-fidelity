"""Share of frames on which each method's M7 correspondence exceeds the linear
baseline r* of the same frame (results/[f3_]m7_bounds.json), matched by frame name.

Writes results/m7_baseline_share.json.
Run: .venv/Scripts/python.exe scripts/m7_baseline_share.py
"""

import json
from pathlib import Path

import numpy as np

RESULTS = Path("results")
METHODS = ("bicubic", "edsr_lite", "rrdb", "swinir_lite", "esrgan", "diffusion",
           "rrdb_l1cont", "rrdb_l1perc", "rrdb_l1gan")


def base(name):
    return name.replace("\\", "/").split("/")[-1]


def main():
    out = {}
    for prefix, track in (("", "adas"), ("f3_", "flame3"), ("f3wc_", "f3wc")):
        pf = json.loads((RESULTS / f"{prefix}m7_bounds.json").read_text())["per_frame"]
        r_lin = {base(n): v for n, v in zip(pf["name"], pf["r_lin"])}
        out[track] = {}
        for m in METHODS:
            p = RESULTS / f"{prefix}{m}_classic_per_frame.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            missing = [n for n in d["names"] if base(n) not in r_lin]
            if missing:
                raise SystemExit(f"{track}/{m}: {len(missing)} frames absent from m7_bounds")
            pairs = [(rec["m7_flat_hf_corr"], r_lin[base(n)])
                     for n, rec in zip(d["names"], d["records"])]
            r, b = np.array(pairs, dtype=float).T
            # A frame whose flat set is too small has no defined baseline or r;
            # it is left out of the share and counted.
            ok = np.isfinite(r) & np.isfinite(b)
            out[track][m] = {"share_above": float(np.mean(r[ok] > b[ok])),
                             "n": int(ok.sum()), "undefined": int((~ok).sum())}
            print(f"{track:7s} {m:13s} {100 * out[track][m]['share_above']:5.1f}%  "
                  f"n={ok.sum()} undefined={(~ok).sum()}")
    (RESULTS / "m7_baseline_share.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
