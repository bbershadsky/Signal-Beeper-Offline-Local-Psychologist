#!/usr/bin/env bash
set -euo pipefail

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { printf '[%s][train][%s] %s\n' "$(ts)" "$1" "$2"; }

TRAIN_FILE="${1:?missing train file}"
VAL_FILE="${2:?missing val file}"
BASE_MODEL_DIR="${3:?missing base model dir}"
LOG_FILE="${4:?missing log file}"

mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

log INFO "starting training bootstrap"
log INFO "train_file=$TRAIN_FILE"
log INFO "val_file=$VAL_FILE"
log INFO "base_model_dir=$BASE_MODEL_DIR"

if [[ ! -f "$TRAIN_FILE" ]]; then
  log ERROR "train file missing"
  exit 2
fi
if [[ ! -f "$VAL_FILE" ]]; then
  log ERROR "val file missing"
  exit 3
fi
if [[ ! -d "$BASE_MODEL_DIR" ]]; then
  log ERROR "base model dir missing"
  exit 4
fi
if [[ -z "$(ls -A "$BASE_MODEL_DIR" 2>/dev/null)" ]]; then
  log ERROR "base model dir is empty"
  exit 5
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  log ERROR "llamafactory-cli not found in current environment"
  log INFO "Install LLaMA-Factory in your airgapped environment before enabling RUN_TRAINING=true"
  exit 6
fi

log INFO "llamafactory-cli found; training command can run"
log INFO "No default training yaml generated in this script by design."
log INFO "Create a local yaml and invoke llamafactory-cli train <yaml>."
