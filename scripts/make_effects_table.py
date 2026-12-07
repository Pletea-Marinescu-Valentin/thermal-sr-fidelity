"""Factorial ablation of the adversarial objective, on both datasets (R2.6).

Every arm is fine-tuned from the same RRDB checkpoint with the same optimizer,
steps and data, and every arm is evaluated at the end of its budget, so the
L1-continued arm absorbs both the extra training and the selection rule. Each
other arm is reported as its paired difference against L1-continued; the first
row of each block reports L1-continued against the selected RRDB, which is the
size of the confound the factorial removes.

Cells hold the median paired difference over sampling units (videos on ADAS,
frames on FLAME 3); a dagger marks a 95% cluster-bootstrap interval that
includes zero. The last column is criterion C6 of the acceptance rule (added
uncorrelated texture against bicubic, results/decision.json), so the table also
shows which arms the rule admits.

Writes paper/table_effects.tex and prints the quantities the prose quotes.
Run: .venv/Scripts/python.exe scripts/make_effects_table.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsrf.data.flame3 import bootstrap_cluster  # noqa: E402
from tsrf.stats import paired_effect  # noqa: E402

RESULTS = Path("results")
OUT = Path("paper/table_effects.tex")

COLS = [
    ("std_lpips",            "LPIPS",       "{:+.4f}"),
    ("m0_rmse_k",            "M0 (K)",      "{:+.3f}"),
    ("m7_flat_hf_amp_ratio", "$a$",         "{:+.3f}"),
    ("m7_flat_hf_corr",      "$r$",         "{:+.3f}"),
]
#: (label, arm, reference arm)
ROWS = [
    (r"$L_1$ cont.\ vs RRDB", "rrdb_l1cont", "rrdb"),
    (r"$+$VGG",                "rrdb_l1perc", "rrdb_l1cont"),
    (r"$+$GAN",                "rrdb_l1gan",  "rrdb_l1cont"),
    (r"ESRGAN",                "esrgan",      "rrdb_l1cont"),
]
TRACKS = [("", "adas", "FLIR ADAS v2"), ("f3_", "flame3", "FLAME~3")]


def load(prefix, model):
    p = RESULTS / f"{prefix}{model}_classic_per_frame.json"
    return json.loads(p.read_text()) if p.exists() else None


def clusters_of(prefix, pf):
    if prefix == "f3_":
        return [bootstrap_cluster(n) for n in pf["names"]]
    return pf.get("clusters") or pf.get("videos")


def effect(prefix, arm, ref, key):
    a, b = load(prefix, arm), load(prefix, ref)
    if a is None or b is None:
        return None
    if a["names"] != b["names"]:
        raise SystemExit(f"{prefix}{arm} vs {ref}: frame lists differ")
    return paired_effect([r.get(key) for r in a["records"]],
                         [r.get(key) for r in b["records"]],
                         clusters=clusters_of(prefix, a))


def main():
    decision = json.loads((RESULTS / "decision.json").read_text())
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{\rev{Factorial ablation from one RRDB checkpoint at matched "
        r"budget and selection: median paired difference against $L_1$-continued "
        r"training ($\dagger$: interval includes zero; ESRGAN: $+$VGG$+$GAN) and C6 against bicubic.}}",
        r"\label{tab:effects}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\footnotesize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        "Arm & " + " & ".join(c[1] for c in COLS) + r" & C6 (mK) \\",
    ]
    prose = {}
    for prefix, track, title in TRACKS:
        lines += [r"\midrule", r"\multicolumn{6}{l}{\textit{" + title + r"}} \\"]
        for label, arm, ref in ROWS:
            cells, minc = [], 1.0
            for key, _, fmt in COLS:
                e = effect(prefix, arm, ref, key)
                if e is None:
                    cells.append("--")
                    continue
                dag = r"$^\dagger$" if e["lo"] <= 0 <= e["hi"] else ""
                s = fmt.format(e["median_diff"])
                if s.lstrip("+-").strip("0.") == "":   # "-0.000" prints as 0.000
                    s = s.lstrip("+-")
                cells.append("$" + s + "$" + dag)
                minc = min(minc, e["sign_consistency"])
                prose[(track, arm, key)] = e
            d = decision.get(track, {}).get(arm)
            cells.append(f"${1000 * d['C6']['mean']:+.0f}$" if d else "--")
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
            if (track, arm, "std_lpips") in prose:
                print(f"{track:7s} {arm:12s} vs {ref:12s} lowest c = {minc:.2f}")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    for (track, arm, key), e in sorted(prose.items()):
        print(f"  {track:7s} {arm:12s} {key:22s} {e['median_diff']:+.4f} "
              f"[{e['lo']:+.4f}, {e['hi']:+.4f}] c={e['sign_consistency']:.2f}")


if __name__ == "__main__":
    main()
