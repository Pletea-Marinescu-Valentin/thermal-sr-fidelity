# Thermal fidelity evaluation for thermal image super-resolution

Code for *Measurement Preservation in Thermal Image Super-Resolution: A
Radiometric Evaluation Protocol* (V. Pletea-Marinescu, M. Ciuciulete,
G. Stamatescu; under review).

Thermal super-resolution is normally evaluated with PSNR, SSIM and LPIPS, none of
which measures whether a reconstruction preserves the physical quantity a thermal
image encodes. This repository implements a deterministic protocol of eight fidelity
metrics defined on radiometric data and expressed in kelvin, together with the
training and evaluation pipeline used to compare six reconstruction methods (bicubic
interpolation, EDSR, RRDB, SwinIR, ESRGAN and a residual diffusion model) on two
independent radiometric datasets recorded by three cameras: 1143 automotive frames
from a FLIR Tau 2, and 738 airborne wildfire frames from a DJI M30T reconstructed by
models trained on an Autel XT709.

## Quick start

The metric suite needs only NumPy, SciPy, OpenCV and Pillow:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e .          # Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe -m pip install pytest
.venv/Scripts/python.exe -m pytest -q                  # tests needing PyTorch are skipped
```

To score your own reconstruction, pass temperatures in kelvin on the
high-resolution grid. No model and no dataset from this study is needed:

```python
from tsrf.metrics import (
    radiometric_error, hotspot_preservation, hallucination_metrics,
    thermal_ordering, cold_region_smoothness, gradient_fidelity,
    texture_scaling, texture_correspondence,
)

# t_gt: radiometric reference, t_sr: its reconstruction, t_lr_up: the
# low-resolution input bicubically upsampled to the same shape (float arrays, K)
m0 = radiometric_error(t_sr, t_gt)                          # rmse_k, mae_k, bias_k
m1 = hotspot_preservation(t_sr, t_gt, delta_k=10.0)         # mask_iou, peak_error_on_gt_support_k
m2 = hallucination_metrics(t_sr, t_gt, t_lr_up, delta_k=10.0)  # n_hallucinated, miss_rate
m3 = thermal_ordering(t_sr, t_gt)                           # spearman_rho, top1_preserved
m4 = cold_region_smoothness(t_sr, t_gt)                     # texture_ratio
m5 = gradient_fidelity(t_sr, t_gt)                          # gradient_ratio, orientation_cosine
m6 = texture_scaling(t_sr, t_gt)                            # flat_delta_hurst
m7 = texture_correspondence(t_sr, t_gt)                     # flat_hf_amp_ratio (a), flat_hf_corr (r)
```

`src/tsrf/eval/runner.py` (`evaluate_frame`) shows the full per-frame protocol,
including PSNR, SSIM and LPIPS, as used for the paper.

## Where each result in the paper comes from

Every table is generated from `results/*.json` by a script, never typed by hand.

| Paper (revised version) | Produced by | Read from |
|---|---|---|
| Table I, metrics, criteria, known outcomes | `phantoms.py`, `positive_control.py`, `make_metrics_table.py` | `results/phantoms.json`, `positive_control.json` |
| Table II, both datasets + acceptance rows | `eval_all.py`, `eval_flame3.py`, `eval_run.py`, `decision_rule.py`, `make_paper_tables.py` | `results/{,f3_}{model}_classic.json`, `decision.json` |
| Table III, factorial ablation | `pipeline_factorial.sh`, `eval_run.py`, `make_effects_table.py` | `results/{,f3_}rrdb_l1*_classic_per_frame.json` |
| Fig. 1, protocol | `make_protocol_figure.py` | none |
| Fig. 2, texture, reference points, hot targets | `make_revision_figure.py` | `f3_figure_ladders.json`, `{,f3_}m7_bounds.json`, `{,f3_}positive_control.json`, `phantoms.json` |
| Sec. III-C, linear baseline and repeatability ceiling | `m7_bounds.py`, `m7_baseline_share.py` | `results/{,f3_}m7_bounds.json`, `m7_baseline_share.json` |
| Sec. IV-A, validity screen | `configs/excluded_frames.json`, `apply_validity_screen.py` | per-frame records |
| Sec. V-E, within-camera control, x2, perceptual variants | `eval_run.py --split f3val`, `--scale 2`, `--extra`, `decision_rule.py` | `results/f3wc_*.json`, `x2_*.json`, `extra_*.json`, `decision.json` |
| Sec. V-E, x2 peak clipping at the normalization ceiling | `range_ceiling.py` | `results/range_ceiling.json` |
| Realistic degradation | `eval_all.py --preset realistic`, `eval_flame3.py --preset realistic` | `results/{,f3_}{model}_realistic.json` |
| Sec. V-C, texture objective | `train.py --texture-weight`, `eval_ablation.py` | `results/{,f3_}edsr_tex*_x4_classic.json` |
| Earlier version (OJIM-26-00232): threshold, M2 and design sweeps | `make_robustness.py`, `m2_sensitivity.py`, `make_sensitivity.py`, `m7_ceiling.py` | `results/robustness.json`, `m2_sensitivity.json`, `sensitivity.json`, `m7_ceiling*.json` |

`scripts/pipeline_revision.sh` runs every GPU job added for the revision in
order (phantoms, factorial evaluation, within-camera control, diffusion, x2,
perceptual variants).

All scripts are in `scripts/`. The aggregated results and the per-frame records
behind them (`results/*_per_frame.json`) are committed, so every table, including
Table II and the paired statistics, can be regenerated from this repository alone,
without the datasets or a GPU.

## Metric suite (`src/tsrf/metrics/`)

| | metric | unit |
|---|---|---|
| M0 | radiometric error (RMSE / MAE / bias) | K |
| M1 | hot-region preservation (IoU, count error, peak position and temperature error) | px, K |
| M2 | hallucinated hot regions, and missed ones | per frame |
| M3 | thermal ordering (does the hottest region stay hottest) | rho |
| M4 | texture fabrication in flat cold regions | ratio |
| M5 | thermal-boundary gradient fidelity | ratio |
| M6 | texture scaling: variance-scaling (Hurst) exponent and box dimension of the emitted texture | — |
| M7 | texture correspondence: does the emitted texture match the measurement, or only its statistics | r, ratio |

PSNR, SSIM and LPIPS are reported alongside for contrast.

M4, M6 and M7 are three views of the same pixels and are meant to be read
together: M4 gives the amount of fine variation a model emits, M6 how that
variation scales with distance, and M7 whether it corresponds to what the
sensor recorded. A model can match the first two while failing the third, which
is what an adversarial model does here.

M7 is a pair, `(a, r)`, and neither coordinate ranks reconstructions on its own:
the blurriest one can hold the highest correspondence precisely because it adds
nothing. The pair is also not aimed at `(1, 1)`. A x4 decimation removes most of
the band this window measures, so the reachable target is the ceiling measured by
`scripts/m7_ceiling.py`: `(0.196, 0.173)` on ADAS and `(0.212, 0.197)` on FLAME 3.
Read against that point, an amplitude near 1 is not a model approaching fidelity
but one emitting several times the fine structure its input can account for.

## Protocol validation

The metrics are checked against references whose answer is known by
construction, rather than only applied to model outputs:

```bash
python scripts/positive_control.py     # phase-randomised surrogates
python scripts/make_robustness.py      # threshold sweep, per-frame separability
python scripts/make_sensitivity.py     # M6/M7 against their own design choices
python scripts/m2_sensitivity.py       # M2 against its four thresholds, not just delta
python scripts/m7_ceiling.py           # how much correspondence is attainable at all
```

`positive_control.py` builds predictions that keep the reference's
low-frequency content and either attenuate the measured texture or replace it
with a phase-randomised surrogate carrying no measured signal at all. The
surrogate preserves the power spectrum exactly, so M4 and M6 rank it as the
more faithful reconstruction and only M7 rejects it; the trained models land on
these controls. `make_sensitivity.py` sweeps the window ladder and the flat-set
definition, and resolves M7 by scale to locate the point below which no method
recovers the measurement.

`m2_sensitivity.py` answers whether the negative result on discrete hallucination
is a property of the models or of M2's thresholds: three of the four leave it at
zero, and the fourth only raises it by mislabelling attenuated real regions as
invented. `m7_ceiling.py` fits the optimal shift-invariant linear predictor of the
reference fine texture from the same input, which is what turns M7 from a purely
comparative score into one with a calibrated reference point, as described above.
It is a ceiling over shift-invariant linear filters only, so a spatially adaptive
model can exceed it, and the L1 regressors do; that is the useful reading, since
falling well below it is then not explained by the information gap.

Outputs are `results/positive_control.json`, `robustness.json`, `sensitivity.json`,
`m2_sensitivity.json` and `m7_ceiling.json`, plus the `f3_` counterparts of the
last two checks, which run on both datasets.

## Data

None of the three datasets is redistributed here.

- **FLIR ADAS v2** (primary, radiometric). Obtain from Teledyne FLIR
  (<https://oem.flir.com/solutions/automotive/adas-dataset-form/>) under its image
  licence agreement, which permits research use and publication but not
  redistribution. The 16-bit T-linear TIFFs in `analyticsData/` are the radiometric
  measurements this study uses; apparent temperature is `raw * 0.04` K.
- **FLAME 3** (second radiometric dataset). Airborne wildfire imagery from two
  cameras. The NADIR plots (Autel XT709) are the training and validation split and
  ship integer rasters whose scale is recovered empirically, `counts/10 - 275.0` in
  Celsius; the CV subset (DJI M30T) is the test split and ships float32 Celsius
  directly. Testing therefore crosses instruments by construction. Obtain from
  IEEE DataPort, <https://doi.org/10.21227/w0mz-aq48>.
- **FLIR-IISR** (secondary, real cross-sensor degradation, 8-bit), from
  <https://github.com/JZD151/Real-IISR>. Used only for the stress test in
  Section V-E; no claims in kelvin are made from it.

## Statistics (`src/tsrf/stats/`)

**The sampling unit differs between the datasets**, and it sets how the bootstrap
resamples and how the paired tests pair. ADAS frames come from continuous video, so
the video is the unit, 17 in the test split. The FLAME 3 CV subset is not video but a
sparse set of frame pairs, empirically independent, so the frame is the unit, 738 of
them; `scripts/check_flame3_independence.py` reports the three measurements behind
that, and `tsrf.data.flame3.bootstrap_cluster` is the single place the rule lives.
This is not a cosmetic choice: clustering FLAME 3 on its fire / no-fire partition
leaves two units, and a paired test over two units cannot return p below 0.5
whatever the data contain, so every comparison came back at p = 1.00 for effects
that are in fact large and consistent.

**Effect sizes carry the claims, not p-values.** Beyond about 25 pairs the
signed-rank test switches to a normal approximation, and on the 738-unit split that
produces nominal values near 1e-112, a 22-sigma extrapolation rather than a
measurement. `paired_effect` therefore reports the paired difference, a bootstrap
interval for that same statistic, and `sign_consistency`, the share of units on
which the difference keeps its sign. The last is what distinguishes a shift present
on almost every frame from an identical average produced by a handful of outliers,
which no p-value can. Significance is reported as a bound, `p_adj < 1e-4`.

**Undefined tests stay undefined.** A comparison between two arms that differ on no
unit at all has no p-value; `holm_bonferroni` keeps such entries as NaN and excludes
them from the multiplicity count, rather than ranking them among the tests that were
performed, where the step-down loop would hand them the running maximum.

## Environment

The results in the paper were produced with Python 3.13.12 on Windows 11 and a
single NVIDIA RTX 5050 GPU. `requirements.txt` pins the exact versions used:

```bash
python -m venv .venv
# PyTorch first, from the CUDA 12.8 index (required for Blackwell, sm_120):
.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e .
```

`pip install -e .[full]` installs the same packages without pinning them.

**Seeds and determinism.** Every training script seeds Python, NumPy and
PyTorch with 1337 (`--seed`), including patch sampling and augmentation. The
diffusion model samples with deterministic DDIM steps from an initial noise
drawn per frame from a generator seeded with 1337 plus the frame's position in
the evaluation order, so a rerun over the same split reproduces it. Training is
not bit-exact: cuDNN may select convolution algorithms nondeterministically and
bf16 autocast is used, so a retrained model differs slightly from the released
checkpoint; evaluating the released checkpoints is the way to reproduce the
reported values.

## Reproducing the results

There are three levels, and each needs strictly more than the previous one. A
reviewer who wants to check the numbers needs only level A; level B checks the
models' outputs against the datasets; level C retrains everything.

| Level | Needs | Time | What it reproduces |
|---|---|---|---|
| A | this repository, Python | minutes | every table, verdict and number in the paper, from the committed per-frame results |
| B | + the three datasets, the released checkpoints, a CUDA GPU | hours | the per-frame results themselves, by re-evaluating the trained models |
| C | + several days of GPU time | days | the trained models, from scratch |

Commands are given for Windows (`.venv/Scripts/python.exe`, as used for the
paper); on Linux or macOS use `.venv/bin/python`, and run the shell pipelines
as `PY=.venv/bin/python bash scripts/<pipeline>.sh`.

### 0. Environment

Set up the environment as in *Environment* above, then:

```bash
git checkout ojim-submission                 # the exact code the paper used
.venv/Scripts/python.exe -m pytest -q        # 156 tests
```

Level A runs on CPU; a CPU-only PyTorch wheel is enough for it.

### A. Tables, verdicts and numbers from the committed results (no data, no GPU)

`results/` holds the aggregate and the per-frame record of every metric, for
every method and frame, together with the outputs of the protocol-validation
scripts. From them:

```bash
python scripts/decision_rule.py        # acceptance criteria C1-C6 -> results/decision.json
python scripts/range_ceiling.py        # C3 split by the 100 C normalization ceiling (x2, x4)
python scripts/m7_baseline_share.py    # frames above the linear baseline -> results/m7_baseline_share.json
python scripts/make_metrics_table.py   # Table I   -> paper/table_metrics.tex
python scripts/make_paper_tables.py    # Table II  -> paper/table_results.tex (+ the other tables)
python scripts/make_effects_table.py   # Table III -> paper/table_effects.tex, prints every paired effect
python scripts/make_protocol_figure.py # Fig. 1    -> paper/fig_protocol.pdf
python scripts/make_revision_figure.py # Fig. 2    -> paper/fig_texture.pdf
```

Only `results/` is read: no dataset, checkpoint or GPU is involved. The
`paper/` folder is created if absent (the manuscript itself is not in the
repository), and the bootstrap uses a fixed seed (1337), so every interval
reproduces exactly. The numbers printed in the paper's text are printed by the
same scripts.

### B. Re-evaluating the released models (datasets + checkpoints + GPU)

**B1. Datasets.** None is redistributed here, because their licences do not
allow it. Download each from its provider, place it as shown, and check it:

| Dataset | Source | File(s) | Place at | MD5 |
|---|---|---|---|---|
| FLIR ADAS v2 | Teledyne FLIR, after accepting its image licence agreement: <https://oem.flir.com/solutions/automotive/adas-dataset-form/> | `FLIR_ADAS_v2.zip` (11.9 GB) | `data/raw/FLIR_ADAS_v2.zip` | `3150533d3a712c598aa110d5513a1671` |
| FLAME 3 | IEEE DataPort, <https://doi.org/10.21227/w0mz-aq48> | `CVSubset.zip` (6.7 GB), `NADIRPlots.zip` (35.0 GB) | repository root | `9462a0fa6318353cdc169fb6c850d3ce`, `77167742b19f408e5faa880315a30748` |
| FLIR-IISR (optional, Sec. V-E stress test) | <https://github.com/JZD151/Real-IISR> | `FLIR-IISR.zip` (1.05 GB) | `data/raw/FLIR-IISR.zip`, extracted to `data/iisr/FLIR-IISR/` | `34d88306698ac801f9be1206dbf203d3` |

```bash
md5sum data/raw/FLIR_ADAS_v2.zip CVSubset.zip NADIRPlots.zip   # compare with the table
```

Disk: the archives take 55 GB; the extracted frames and the two packed caches
(x4 and x2, 11 GB each) about 40 GB more. The archives can be deleted once
extracted.

**B2. Preparation.**

```bash
# FLIR ADAS v2: thermal frames only, then the radiometric check of the 0.04 K/count gain
python scripts/extract_adas_thermal.py                 # data/raw/FLIR_ADAS_v2.zip -> data/adas
python scripts/validate_radiometric_scale.py           # person boxes vs ambient, both candidate gains
python scripts/pack_dataset.py                         # x4 LR/HR cache in data/cache (splits are committed)
TSRF_SCALE=2 TSRF_CACHE=data/cache_x2 python scripts/pack_dataset.py   # x2 cache

# FLAME 3: extracts both archives from the repository root into data/flame3
python scripts/extract_flame3.py
python scripts/validate_flame3_scale.py                # recovers the XT709 offset, 275.00
python scripts/check_flame3_independence.py            # why the frame is the sampling unit
python scripts/pack_flame3.py
```

The splits (`configs/splits.json`), the scaler (`configs/scaler.json`) and the
validity screen (`configs/excluded_frames.json`, one frame) are committed, so
evaluation runs on exactly the frames of the paper.

**B3. Checkpoints.** The trained models are assets of the GitHub release of
the `ojim-submission` tag; the script downloads them into `runs/` and checks
each against `configs/checkpoints.sha256`:

```bash
python scripts/download_checkpoints.py                 # all of them
python scripts/download_checkpoints.py rrdb esrgan     # or only runs whose name matches
```

**B4. Evaluation.** Each command rewrites the corresponding files in `results/`;
level A then rebuilds the tables from them. Without `--force`, `eval_all.py` and
`eval_flame3.py` reuse the committed per-frame records and only re-aggregate.

```bash
python scripts/eval_all.py --preset classic --force    # FLIR ADAS v2: bicubic, EDSR, RRDB, SwinIR, ESRGAN
python scripts/eval_all.py --preset realistic --force
python scripts/eval_flame3.py --preset classic --force # FLAME 3, same methods
python scripts/eval_flame3.py --preset realistic --force
for m in rrdb_l1cont rrdb_l1perc rrdb_l1gan diffusion; do   # factorial arms and diffusion
  python scripts/eval_run.py --dataset adas   --method $m
  python scripts/eval_run.py --dataset flame3 --method $m
done
python scripts/eval_run.py --dataset flame3 --split f3val --method esrgan   # within-camera control (any method)
python scripts/eval_run.py --dataset adas --scale 2 --method esrgan         # x2 (bicubic, rrdb, esrgan)
python scripts/eval_run.py --dataset adas --method esrgan --extra           # LPIPS-VGG, DISTS, contrast stretch
python scripts/eval_ablation.py --run runs/edsr_tex_x4_classic              # texture-objective arms
python scripts/eval_iisr.py --model esrgan                                  # FLIR-IISR stress test
```

**B5. Protocol validation** (constructed references with known outcomes and
the M7 reference points):

```bash
python scripts/phantoms.py --frames 100                # exact metric checks + synthetic hot targets
python scripts/positive_control.py                     # attenuated / phase-randomized texture
python scripts/positive_control.py --dataset flame3
python scripts/m7_bounds.py --dataset adas             # linear baseline, repeatability ceiling, shifts
python scripts/m7_bounds.py --dataset flame3
```

### C. Retraining from scratch

Each pipeline is resume-safe: rerunning it continues from the last checkpoint,
and finished runs are skipped. Times are for the single 8 GB RTX 5050 laptop
GPU used for the paper.

```bash
bash scripts/pipeline.sh              # FLIR ADAS v2: EDSR, RRDB, SwinIR (100k steps each), ESRGAN (50k)
bash scripts/pipeline_flame3.sh       # FLAME 3: the same methods at half the budget
bash scripts/pipeline_factorial.sh    # factorial arms from the RRDB checkpoints
bash scripts/pipeline_revision.sh     # phantoms, evaluations, diffusion, x2, perceptual variants
```

For scale: RRDB on FLIR ADAS v2 (100k steps) took about 7 h, ESRGAN (50k
steps) about 4 h, and ESRGAN on FLAME 3 (25k steps) about 1.6 h. Individual
commands, for example a single model:

```bash
python scripts/train.py edsr_lite --steps 100000 --resume
python scripts/train_gan.py --pretrained runs/rrdb_x4_classic/best.pt --steps 50000 --batch 8 --patch 32 --resume
python scripts/train_diffusion.py --dataset adas --steps 100000
```

Every training script seeds Python, NumPy and PyTorch (`--seed`, default 1337).
A retrained model is close to, but not bit-identical with, the released one
(see *Seeds and determinism* above); the released checkpoints are what
reproduces the reported values exactly.

### Other analyses

The checks behind the robustness and sensitivity statements, and the earlier
figures, each have their own script:

```bash
python scripts/verify_datasets.py               # archives present and readable
python scripts/train.py edsr_lite --steps 100000 --resume
python scripts/train_gan.py --pretrained runs/rrdb_x4_classic/best.pt \
    --steps 50000 --batch 8 --patch 32 --resume   # ESRGAN, from the converged RRDB
python scripts/eval_all.py --preset classic     # + paired significance tests
python scripts/eval_iisr.py --model esrgan      # cross-sensor stress test
python scripts/make_figures.py                  # qualitative overlays
python scripts/make_texture_figure.py           # Fig. 2, a flat region close up
python scripts/make_scaling_figure.py           # M6/M7 ladder and plane
python scripts/positive_control.py              # constructed references (protocol check)
python scripts/make_robustness.py               # threshold sweep + per-frame separability
python scripts/make_sensitivity.py              # M6/M7 vs their design choices
python scripts/eval_ablation.py --run runs/edsr_tex_x4_classic   # texture-loss arm
python scripts/m7_ceiling.py                    # attainable correspondence
python scripts/m2_sensitivity.py                # M2 against its own thresholds
python scripts/make_paper_tables.py             # LaTeX tables from results/*.json
python scripts/make_report.py                   # assembles results/REPORT.md
python scripts/make_effects_table.py            # paired effect sizes, both datasets
python scripts/make_flame3_figure.py            # the replication figure
python scripts/make_protocol_figure.py          # Fig. 1, the protocol end to end
```

## What is and is not in this repository

Included: the metric suite, models, training and evaluation code, experiment
configurations, split lists, the aggregated and per-frame results behind every
table, and the protocol-validation outputs (`positive_control.json`,
`robustness.json`, `sensitivity.json`, `m2_sensitivity.json`, `m7_ceiling.json`,
and their `f3_` counterparts where the check runs on both datasets).

The trained checkpoints behind the paper's numbers (`best.pt` for the
regressors, `last.pt` for ESRGAN, the factorial arms, the texture-objective arms
and the diffusion model) are attached to the GitHub release of the
`ojim-submission` tag, since several exceed GitHub's per-file limit for git.
`configs/checkpoints.sha256` lists every one of them:

```bash
python scripts/download_checkpoints.py   # into runs/, each verified against
                                         # configs/checkpoints.sha256
```

Not included: dataset files, which their licences do not allow us to redistribute,
and rendered figures derived from the source imagery; both are regenerable with
the commands above once the datasets are obtained.

Also not included: the `paper/` directory holding the manuscript, its figures
and its generated tables. The code that produces those artefacts is here, but
the manuscript itself is kept out of the public repository.

## Training with the texture objective

The multi-scale texture loss of `src/tsrf/train/losses.py` is off by default;
every model in the main table is trained with L1 alone. The ablation fine-tunes
the selected L1 regressor at two weights, on each dataset:

```bash
# ADAS: 15000 steps, 15% of that track's 100k budget
python scripts/train.py edsr_lite --steps 15000 --lr 5e-5 --texture-weight 0.005 \
    --init-from runs/edsr_lite_x4_classic/best.pt --out runs/edsr_tex_x4_classic
python scripts/eval_ablation.py --run runs/edsr_tex_x4_classic

# FLAME 3: 7500 steps, the same fraction of a 50k budget
python scripts/train.py edsr_lite --dataset flame3 --steps 7500 --val-every 500 \
    --texture-weight 0.005 --init-from runs/edsr_lite_x4_classic_flame3/best.pt \
    --out runs/edsr_tex_x4_classic_flame3
python scripts/eval_ablation.py --dataset flame3 --run runs/edsr_tex_x4_classic_flame3
```

Two naming traps. The run `edsr_tex_*` carries the **larger** weight, 5e-3, and
`edsr_tex2_*` the smaller, 2e-3, which is the opposite of what the names suggest;
the commands above show which run carries which weight. And
these arms are evaluated at `last.pt`, not `best.pt`: selecting by validation PSNR
would select against the objective under test, since the texture term buys
statistics by spending pixel accuracy.

## Tests

```bash
python -m pytest tests/ -q
```

156 tests. The metric suite is exercised on synthetic scenes with known answers,
the fractal metrics against synthetic fractional Brownian surfaces of known Hurst
exponent and against the two limits bracketing them, white detector noise (H = 0)
and a smooth bandlimited field (H = 1). The rest cover the degradation pipeline,
the models, the statistics, and the FLAME 3 radiometry and sampling-unit rule.

Several tests exist because the bug they pin was real and silent:

- a NaN p-value inheriting the running maximum of the Holm correction, reporting
  an untestable comparison as `p_adj = 2e-59`;
- a bootstrap resampling the mean while the median was printed, putting the
  estimate outside its own interval on skewed differences;
- two FLAME 3 subsets numbering their frames from 00001 independently, which an
  unqualified cluster label merged into shared units;
- a texture loss that scores two independent draws from the same distribution as
  a near-perfect match, which is the property the paper's argument rests on.

## License

The code is released under the MIT License (`LICENSE`). The datasets are not
covered by it: each remains under its provider's terms (see *Data*). If you use
the protocol or the code, please cite the paper; `CITATION.cff` gives the
software citation.
