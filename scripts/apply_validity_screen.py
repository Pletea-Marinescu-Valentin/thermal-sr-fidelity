"""Remove screened-out frames from existing FLIR ADAS v2 results and re-aggregate.

Every metric is computed per frame, so excluding a frame needs no new
inference: the per-frame records are filtered and the cluster-bootstrap
aggregates recomputed. Paired comparisons are rebuilt afterwards by
`eval_all.py`, which reuses the filtered per-frame files.

Run: .venv/Scripts/python.exe scripts/apply_validity_screen.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsrf.eval import aggregate  # noqa: E402
from tsrf.eval.runner import excluded_frames  # noqa: E402

RESULTS = Path("results")


def main():
    bad = excluded_frames()
    for pf_path in sorted(RESULTS.glob("*_per_frame.json")):
        if pf_path.name.startswith(("f3", "iisr", "x2_")):
            continue
        pf = json.loads(pf_path.read_text())
        keep = [i for i, n in enumerate(pf["names"]) if n not in bad]
        if len(keep) == len(pf["names"]):
            print(f"  {pf_path.name}: clean")
            continue
        clusters_key = "videos" if "videos" in pf else "clusters"
        for k in ("names", "videos", "clusters", "records"):
            if k in pf:
                pf[k] = [pf[k][i] for i in keep]
        pf_path.write_text(json.dumps(pf, indent=1))
        agg_path = pf_path.with_name(pf_path.name.replace("_per_frame.json", ".json"))
        if agg_path.exists():
            agg = json.loads(agg_path.read_text())
            agg["aggregate"] = aggregate(pf["records"], pf[clusters_key])
            agg["n_frames"] = len(pf["records"])
            agg["validity_screen"] = sorted(bad)
            agg.pop("tests", None)   # paired tests are rebuilt by eval_all.py
            agg_path.write_text(json.dumps(agg, indent=1))
        print(f"  {pf_path.name}: {len(keep)} frames kept, aggregate recomputed")


if __name__ == "__main__":
    main()
