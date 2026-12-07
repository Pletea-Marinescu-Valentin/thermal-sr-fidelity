#!/usr/bin/env bash
# Factorial objective ablation (reviewer request: separate the perceptual and the
# adversarial term). Every arm starts from the same L1 RRDB checkpoint the ESRGAN
# was fine-tuned from, runs the same number of steps with the same optimiser,
# batch, patch and learning-rate schedule, and is evaluated at the end of its
# budget, exactly like the existing ESRGAN (= L1 + perceptual + adversarial).
#
#   l1cont : L1 only (continued training; controls for extra steps and selection)
#   l1perc : L1 + VGG perceptual
#   l1gan  : L1 + adversarial
#
# Resume-safe: a finished arm (DONE marker) is skipped, an interrupted one resumes.
set -u
PY="${PY:-.venv/Scripts/python.exe}"   # Linux/macOS: PY=.venv/bin/python bash scripts/...
LOG="runs/logs"
mkdir -p "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*"; }

arm_flags() {
  case "$1" in
    l1cont) echo "--no-perceptual --w-gan 0" ;;
    l1perc) echo "--w-gan 0" ;;
    l1gan)  echo "--no-perceptual" ;;
  esac
}

run_arm() {  # dataset arm
  local ds="$1" arm="$2" suffix="" steps=50000 pre="runs/rrdb_x4_classic/best.pt"
  if [ "$ds" = "flame3" ]; then
    suffix="_flame3"; steps=25000; pre="runs/rrdb_x4_classic_flame3/best.pt"
  fi
  local out="runs/rrdb_${arm}_x4_classic${suffix}"
  if [ -f "$out/DONE" ]; then log "SKIP $arm $ds"; return 0; fi
  log "TRAIN $arm $ds ($steps steps)"
  # shellcheck disable=SC2046
  "$PY" -u scripts/train_gan.py --dataset "$ds" --pretrained "$pre" \
      --steps "$steps" --batch 8 --patch 32 --val-every 2500 --resume \
      --out "$out" $(arm_flags "$arm") \
      >>"$LOG/factorial_${arm}${suffix}.log" 2>&1 \
    && touch "$out/DONE" && log "DONE $arm $ds" \
    || { log "FAILED $arm $ds"; return 1; }
}

for ds in flame3 adas; do
  for arm in l1cont l1perc l1gan; do
    run_arm "$ds" "$arm" || exit 1
  done
done
log "ALL DONE"
