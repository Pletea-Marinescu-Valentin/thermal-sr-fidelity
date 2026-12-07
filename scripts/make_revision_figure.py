"""Figure 2 of the revision: texture composition, reference points, and hot targets.

(a) FLAME 3 texture amplitude across window sizes (the M6 ladder; cached by
    make_flame3_figure.py).
(b) Amplitude-correspondence plane for both datasets: methods (open: FLIR ADAS
    v2, filled: FLAME 3), constructed controls, and the per-frame median of the
    linear baseline (eq. wiener) as a star.
(c) Correspondence of the reference with itself under a subpixel shift, the
    sensitivity of M7 to misregistration, with the methods' r for scale.
(d) Peak recovery of synthetic hot targets against diameter (slit-response
    style), median over targets of all contrasts, for each method.

Run: .venv/Scripts/python.exe scripts/make_revision_figure.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from make_flame3_figure import ladders  # noqa: E402
from tsrf.metrics.fractal import DEFAULT_SCALES  # noqa: E402

RESULTS = Path("results")
OUT = Path("paper/fig_texture.pdf")

STYLE = {  # key: (label, colour, marker)
    "bicubic": ("Bicubic", "tab:gray", "s"),
    "edsr_lite": ("EDSR", "tab:blue", "o"),
    "rrdb": ("RRDB", "tab:cyan", "v"),
    "swinir_lite": ("SwinIR", "tab:purple", "^"),
    "esrgan": ("ESRGAN", "tab:red", "D"),
    "diffusion": ("Diffusion", "tab:orange", "P"),
}
FS = 7


def agg(prefix, model, key):
    p = RESULTS / f"{prefix}{model}_classic.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["aggregate"][key]["mean"]


def panel_ladder(ax):
    ref, lad = ladders(738)
    w = np.array(DEFAULT_SCALES, dtype=float)
    ax.loglog(w, ref, "k-", marker="*", ms=7, lw=1.8, label="Reference", zorder=3)
    for key in ("bicubic", "edsr_lite", "rrdb", "esrgan"):
        label, colour, marker = STYLE[key]
        ax.loglog(w, lad[key], color=colour, marker=marker, ms=3.5, lw=1.1,
                  ls="--" if key == "esrgan" else "-", label=label)
    ax.set_xticks(w)
    ax.set_xticklabels([str(int(v)) for v in w])
    ax.set_xticks([], minor=True)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.05, 0.1, 0.2, 0.4])
    ax.set_xlabel(r"window $w$ [px]", fontsize=FS)
    ax.set_ylabel(r"$\overline{\sigma_w}$ over $F$ [K]", fontsize=FS)
    ax.legend(fontsize=5.8, frameon=False, loc="lower right", handlelength=1.6)
    ax.set_title("(a) FLAME 3 texture ladder", fontsize=FS + 0.5)


def panel_plane(ax):
    ax.axhline(0, color="0.85", lw=0.6)
    for tag, prefix, filled in (("adas", "", False), ("flame3", "f3_", True)):
        for key, (label, colour, marker) in STYLE.items():
            a, r = agg(prefix, key, "m7_flat_hf_amp_ratio"), agg(prefix, key, "m7_flat_hf_corr")
            if a is None:
                continue
            ax.scatter(a, r, marker=marker, s=26, zorder=4,
                       facecolor=colour if filled else "none", edgecolor=colour,
                       linewidths=1.0)
        pc = RESULTS / f"{prefix}positive_control.json"
        if pc.exists():
            c = json.loads(pc.read_text())["aggregate"]
            for arm, mk in (("attenuated", "+"), ("fabricated_local", "x")):
                ax.scatter(c[arm]["m7_flat_hf_amp_ratio"]["mean"],
                           c[arm]["m7_flat_hf_corr"]["mean"], marker=mk, s=30,
                           color="0.35", alpha=0.95 if filled else 0.5, zorder=5)
        b = json.loads((RESULTS / f"{prefix}m7_bounds.json").read_text())["summary"]
        ax.scatter(b["a_lin"]["median"], b["r_lin"]["median"], marker="*", s=70,
                   zorder=6, facecolor="k" if filled else "none", edgecolor="k",
                   linewidths=1.0)
    ax.annotate("linear\nbaseline", (0.15, 0.16), textcoords="offset points",
                xytext=(14, 26), fontsize=5.8, ha="center",
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))
    ax.annotate("attenuated", (0.37, 0.88), textcoords="offset points",
                xytext=(0, -12), fontsize=5.8, color="0.35", ha="center")
    ax.annotate("fabricated", (1.05, 0.01), textcoords="offset points",
                xytext=(0, 12), fontsize=5.8, color="0.35", ha="center")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", mfc="none", mec="0.3", ms=4, label="ADAS"),
        Line2D([], [], marker="o", ls="none", mfc="0.3", mec="0.3", ms=4, label="FLAME 3")],
        fontsize=5.8, frameon=False, loc="center right", handletextpad=0.2)
    ax.set_xlim(0.0, 1.35)
    ax.set_ylim(-0.08, 1.0)
    ax.set_xlabel(r"amplitude ratio $a$", fontsize=FS)
    ax.set_ylabel(r"correspondence $r$", fontsize=FS)
    ax.set_title("(b) amplitude--correspondence", fontsize=FS + 0.5)


def panel_shift(ax):
    for prefix, name, ls in (("", "ADAS", "--"), ("f3_", "FLAME 3", "-")):
        s = json.loads((RESULTS / f"{prefix}m7_bounds.json").read_text())["summary"]
        d = [0.0, 0.1, 0.25, 0.5, 1.0]
        med = [1.0] + [s[f"r_shift_{x}"]["median"] for x in d[1:]]
        lo = [1.0] + [s[f"r_shift_{x}"]["p5"] for x in d[1:]]
        hi = [1.0] + [s[f"r_shift_{x}"]["p95"] for x in d[1:]]
        ax.plot(d, med, color="k", ls=ls, marker="o", ms=3, lw=1.1, label=name)
        ax.fill_between(d, lo, hi, color="0.6", alpha=0.25, lw=0)
    for key in ("rrdb", "esrgan"):
        r = agg("", key, "m7_flat_hf_corr")
        label, colour, _ = STYLE[key]
        ax.axhline(r, color=colour, lw=0.9, ls=":")
        ax.text(0.02, r + 0.015, f"{label}, ADAS", fontsize=5.6, color=colour,
                ha="left", va="bottom")
    ax.set_xlabel("misregistration [px]", fontsize=FS)
    ax.set_ylabel(r"$r$ of reference with shifted self", fontsize=FS)
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=5.8, frameon=False, loc="upper right")
    ax.set_title("(c) sensitivity to registration", fontsize=FS + 0.5)


def panel_targets(ax):
    p = RESULTS / "phantoms.json"
    recs = json.loads(p.read_text())["part_b"]
    blurs = sorted({r.get("blur_px", 0.5) for r in recs})
    for key in ("bicubic", "edsr_lite", "rrdb", "esrgan", "diffusion"):
        if key not in {r["method"] for r in recs}:
            continue
        label, colour, marker = STYLE[key]
        for blur, ls in zip(blurs, ("-", "--")):
            sel = [r for r in recs if r["method"] == key and r.get("blur_px", 0.5) == blur]
            ds = sorted({r["diameter_px"] for r in sel})
            med = [np.median([r["sr_peak_k"] / r["ref_peak_k"] for r in sel
                              if r["diameter_px"] == d]) for d in ds]
            ax.plot(ds, med, color=colour, ls=ls, marker=marker, ms=3, lw=1.0,
                    label=label if blur == blurs[0] else None)
    ax.axhline(1.0, color="0.5", lw=0.7)
    ax.set_xscale("log")
    ax.set_xticks([2, 4, 8, 16, 24])
    ax.set_xticklabels(["2", "4", "8", "16", "24"])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("target diameter [px]", fontsize=FS)
    ax.set_ylabel("peak recovered / reference", fontsize=FS)
    ax.legend(fontsize=5.8, frameon=False, loc="lower right")
    ax.set_title("(d) synthetic hot targets", fontsize=FS + 0.5)


def main():
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05))
    panel_ladder(axes[0])
    panel_plane(axes[1])
    panel_shift(axes[2])
    panel_targets(axes[3])
    for ax in axes:
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
