#!/usr/bin/env bash
# Every GPU job of the OJIM revision after the factorial ablation, in order.
# Resume-safe: each step writes a marker under runs/markers and is skipped once
# done; training steps resume from last.pt.
set -u
PY="${PY:-.venv/Scripts/python.exe}"   # Linux/macOS: PY=.venv/bin/python bash scripts/...
LOG="runs/logs"
MK="runs/markers"
mkdir -p "$LOG" "$MK"
DIFF_STEPS_ADAS=${DIFF_STEPS_ADAS:-100000}
DIFF_STEPS_F3=${DIFF_STEPS_F3:-50000}

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

step() {  # name logfile command...
  local name="$1" logf="$2"; shift 2
  if [ -f "$MK/$name" ]; then log "SKIP $name"; return 0; fi
  log "RUN  $name"
  if "$@" >>"$LOG/$logf" 2>&1; then touch "$MK/$name"; log "DONE $name"
  else log "FAIL $name (see $LOG/$logf)"; FAILED=$((FAILED + 1)); return 1; fi
}
FAILED=0

# wait for the factorial ablation, which owns the GPU until it finishes
while ! grep -q "ALL DONE" "$LOG/pipeline_factorial.log" 2>/dev/null; do sleep 300; done

step phantoms phantoms.log "$PY" -u scripts/phantoms.py --frames 100

# factorial arms and within-camera control (no training)
for ds in flame3 adas; do
  for m in rrdb_l1cont rrdb_l1perc rrdb_l1gan; do
    step "eval_${ds}_${m}" "eval_revision.log" "$PY" -u scripts/eval_run.py --dataset "$ds" --method "$m"
  done
done
for m in bicubic edsr_lite rrdb swinir_lite esrgan rrdb_l1cont rrdb_l1perc rrdb_l1gan; do
  step "eval_f3wc_${m}" "eval_revision.log" "$PY" -u scripts/eval_run.py --dataset flame3 --split f3val --method "$m"
done

# residual diffusion model
step train_diff_flame3 diffusion_flame3.log "$PY" -u scripts/train_diffusion.py --dataset flame3 --steps "$DIFF_STEPS_F3"
step train_diff_adas diffusion_adas.log "$PY" -u scripts/train_diffusion.py --dataset adas --steps "$DIFF_STEPS_ADAS"
step eval_flame3_diffusion eval_revision.log "$PY" -u scripts/eval_run.py --dataset flame3 --method diffusion
step eval_adas_diffusion eval_revision.log "$PY" -u scripts/eval_run.py --dataset adas --method diffusion

# x2 scale factor on FLIR ADAS v2: the controlled pair and bicubic
export TSRF_CACHE=data/cache_x2
step train_rrdb_x2 rrdb_x2.log "$PY" -u scripts/train.py rrdb --scale 2 --steps 50000 \
     --batch 16 --patch 48 --val-every 2500 --resume
step train_esrgan_x2 esrgan_x2.log "$PY" -u scripts/train_gan.py --scale 2 \
     --pretrained runs/rrdb_x2_classic/best.pt --steps 25000 --batch 8 --patch 32 \
     --val-every 2500 --resume
unset TSRF_CACHE
for m in bicubic rrdb esrgan; do
  step "eval_x2_${m}" eval_revision.log "$PY" -u scripts/eval_run.py --dataset adas --scale 2 --method "$m"
done

# additional perceptual metrics (R1.6)
for ds in adas flame3; do
  for m in bicubic edsr_lite rrdb swinir_lite esrgan diffusion; do
    step "extra_${ds}_${m}" extra.log "$PY" -u scripts/eval_run.py --dataset "$ds" --method "$m" --extra
  done
done
# "ALL DONE" only when every step succeeded: a monitor waiting for it must not
# mistake a run that failed step after step (e.g. out of memory) for a finished one
if [ "$FAILED" -eq 0 ]; then log "ALL DONE"; else log "FINISHED WITH $FAILED FAILED STEP(S); rerun to resume"; fi
