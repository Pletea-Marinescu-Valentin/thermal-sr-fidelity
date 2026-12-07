"""Figure 1: the protocol from measurement to acceptance decision.

Top row, the measurement chain: a radiometric reference frame is degraded in
the floating-point domain, reconstructed by the stage under test and by the
reference processing (bicubic interpolation), and both are compared with the
reference in kelvin. Bottom row, what the comparison feeds: the decisive
fidelity metrics enter six acceptance criteria with tolerances fixed from the
instrument, the image-quality and single-image texture statistics are reported
but never decide, and constructed references with known outcomes calibrate the
metrics. Drawn so that the text can walk through it stage by stage (R3.1).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("paper/fig_protocol.pdf")

INK = "#1a1a1a"
GREY = "#555555"
MEASURE = "#d8e6f2"
MODEL = "#e8e8e8"
FIDELITY = "#f6dcd6"
PERCEPT = "#efefef"
DECIDE = "#e2efda"


def box(ax, x, y, w, h, label, sub=None, face=MODEL, fs=7.0, dashed=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.018",
        linewidth=0.8, edgecolor=INK, facecolor=face, clip_on=False,
        linestyle=(0, (3, 2)) if dashed else "-"))
    cy = y + h / 2 + (0.032 if sub else 0)
    ax.text(x + w / 2, cy, label, ha="center", va="center", fontsize=fs, color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.045, sub, ha="center", va="center",
                fontsize=5.9, color=GREY, style="italic")


def arrow(ax, p0, p1, rad=0.0, dashed=False, color=INK):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=7.5, linewidth=0.8, color=color,
        linestyle=(0, (3, 2)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}"))


def label(ax, x, y, s, color=GREY):
    ax.text(x, y, s, ha="center", va="center", fontsize=5.9, color=color,
            style="italic")


def main():
    fig, ax = plt.subplots(figsize=(7.1, 1.68))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.17, 1.08)
    ax.axis("off")

    # ---- top row: measurement chain
    y, h = 0.70, 0.19
    box(ax, 0.000, y, 0.150, h, r"Reference $T_{\mathrm{ref}}$", "radiometric, kelvin",
        face=MEASURE)
    box(ax, 0.190, y, 0.135, h, "Degradation", r"$\times s$, float domain")
    box(ax, 0.365, y + 0.115, 0.150, 0.13, r"SR under test $\to T_{\mathrm{sr}}$", fs=6.6)
    box(ax, 0.365, y - 0.055, 0.150, 0.13, r"Bicubic $\to T_{\mathrm{bic}}$", fs=6.6)
    box(ax, 0.560, y, 0.170, h, "Metrics M0–M7", "in kelvin, vs $T_{\\mathrm{ref}}$",
        face=FIDELITY)
    box(ax, 0.775, y, 0.225, h, "Paired differences", "per sampling unit, bootstrap CI")
    mid = y + h / 2
    arrow(ax, (0.150, mid), (0.190, mid))
    arrow(ax, (0.325, mid), (0.365, y + 0.18))
    arrow(ax, (0.325, mid), (0.365, y + 0.01))
    arrow(ax, (0.515, y + 0.18), (0.560, mid + 0.02))
    arrow(ax, (0.515, y + 0.01), (0.560, mid - 0.02))
    arrow(ax, (0.730, mid), (0.775, mid))
    # the reference re-enters at the metric stage
    arrow(ax, (0.075, y + h), (0.645, y + h), rad=-0.10, dashed=True)
    label(ax, 0.36, 1.050, "reference measurement")

    # ---- bottom row: what the comparison feeds
    gy, gh = 0.19, 0.25
    box(ax, 0.000, gy, 0.220, gh, "Known-outcome references",
        "attenuated / fabricated texture,\nphantom hot targets", face=MEASURE, fs=6.6)
    box(ax, 0.255, gy, 0.200, gh, "Reported, not decisive",
        "PSNR, SSIM, LPIPS,\nM4, M5, M6", face=PERCEPT, fs=6.6, dashed=True)
    box(ax, 0.490, gy, 0.250, gh, "Acceptance criteria C1–C6",
        "tolerances from NETD,\nguarded acceptance", face=DECIDE, fs=6.6)
    box(ax, 0.775, gy, 0.225, gh, "Verdict", "admissible only if\nall criteria pass",
        face=DECIDE, fs=6.6)
    arrow(ax, (0.190, gy + gh), (0.620, y - 0.005), rad=0.0, dashed=True)
    label(ax, 0.300, 0.565, "calibrate")
    arrow(ax, (0.887, y), (0.660, gy + gh), rad=0.0)
    arrow(ax, (0.645, y), (0.355, gy + gh), rad=0.0, dashed=True)
    arrow(ax, (0.740, gy + gh / 2), (0.775, gy + gh / 2))

    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=170, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
