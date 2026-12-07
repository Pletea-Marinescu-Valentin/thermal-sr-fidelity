"""Table I: each metric, the decision it protects, its acceptance criterion, and its
response to a constructed reference with a known outcome (R1.3, R3.2).

Reads results/phantoms.json (exact metric checks) and results/positive_control.json
(texture surrogates); tolerances come from scripts/decision_rule.py.

Run: .venv/Scripts/python.exe scripts/make_metrics_table.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_rule import TOL  # noqa: E402

RESULTS = Path("results")
OUT = Path("paper/table_metrics.tex")


def main():
    pa = json.loads((RESULTS / "phantoms.json").read_text())["part_a"]
    pc = json.loads((RESULTS / "positive_control.json").read_text())["aggregate"]
    att, fab = pc["attenuated"], pc["fabricated_local"]

    def m(d, k):
        return d[k]["mean"]

    inv = pa["m2_invented"]
    miss = pa["m2_missed"]
    big = [k for k in inv if int(k) >= 6]
    inv_big = min(inv[k] for k in big)
    miss_big = min(miss[k] for k in big)
    mk = 1000 * TOL["C1"]

    arrow = r"$\to$"
    rows = [
        (r"M0 RMSE, bias", "absolute temperature",
         rf"C1: increase $\leq$ {mk:.0f}~mK",
         rf"bias $+0.5$~K {arrow} {pa['m0_rmse']:.3f}, {pa['m0_bias']:.3f}~K"),
        (r"M1 IoU, peak error", "extent and peak of hot regions",
         rf"C2: IoU loss $\leq$ {TOL['C2']:g}; C3: increase $\leq$ {mk:.0f}~mK",
         rf"peak $+2$~K {arrow} {pa['m1_peak']:.3f}~K"),
        (r"M2 invented, missed", "false alarms, missed defects",
         rf"C4: $\leq$ {TOL['C4']:g} invented per frame",
         rf"one added / erased {arrow} {inv_big:.2f} / {miss_big:.2f} ($\geq$6~px)"),
        (r"M3 $\rho_s$", "comparative inspection",
         rf"C5: loss $\leq$ {TOL['C5']:g}",
         rf"two hottest swapped (0.900) {arrow} {pa['m3_rho']:.3f}"),
        (r"M4 $R_{\mathrm{tex}}$", "amount of fine variation", "reported only",
         rf"attenuated / fabricated {arrow} {m(att, 'm4_texture_ratio'):.3f} / {m(fab, 'm4_texture_ratio'):.3f}"),
        (r"M5 $R_{\mathrm{grad}}$, orientation", "edges of hot objects", "reported only",
         rf"contrast $\times 0.5$ {arrow} {pa['m5_ratio']:.3f}, {pa['m5_cos']:.3f}"),
        (r"M6 $\Delta\hat{H}$", "character of texture", "reported only",
         rf"attenuated / fabricated {arrow} ${m(att, 'm6_flat_delta_hurst'):+.3f}$ / ${m(fab, 'm6_flat_delta_hurst'):+.3f}$"),
        (r"M7 $a$, $r$", "correspondence to measurement",
         rf"C6: added $f$ $\leq$ {mk:.0f}~mK",
         rf"attenuated / fabricated {arrow} $r$ = {m(att, 'm7_flat_hf_corr'):.3f} / {m(fab, 'm7_flat_hf_corr'):.3f}"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\rev{Metrics, the decision each protects, acceptance criteria, and response to constructed references with a known outcome (FLIR ADAS v2).}}",
        r"\label{tab:metrics}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\footnotesize",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Metric & Protects & Criterion (tolerance) & Known outcome $\to$ measured \\",
        r"\midrule",
    ]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
