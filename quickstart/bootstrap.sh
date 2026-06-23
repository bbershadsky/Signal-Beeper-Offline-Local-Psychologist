#!/usr/bin/env bash
set -euo pipefail

QUICKSTART_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$QUICKSTART_DIR"
SCRIPTS_DIR="$QUICKSTART_DIR/scripts"
CONFIG_DIR="$QUICKSTART_DIR/config"
INPUT_DIR="$QUICKSTART_DIR/input/signal"
OUT_DIR="$QUICKSTART_DIR/out"
LOGS_DIR="$QUICKSTART_DIR/logs"

RUNTIME_ENV="$CONFIG_DIR/runtime.env"
RUNTIME_ENV_EXAMPLE="$CONFIG_DIR/runtime.env.example"

DEBUG=false
DRY_RUN=false

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { printf '[%s][bootstrap][%s] %s\n' "$(ts)" "$1" "$2"; }
fail() { log ERROR "$1"; exit "${2:-1}"; }

run_cmd() {
  local label="$1"
  shift
  log INFO "stage=$label"
  log DEBUG "exec: $*"
  if [[ "$DRY_RUN" == "true" ]]; then
    log INFO "dry-run: skipped $label"
    return 0
  fi
  "$@"
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --debug) DEBUG=true ;;
      --dry-run) DRY_RUN=true ;;
      *) fail "unknown arg: $1" 9 ;;
    esac
    shift
  done
}

ensure_runtime_env() {
  # Preserve caller-provided env overrides (e.g. OFFLINE_ASSERT_MODE=lan_only ...).
  local o_run_training="${RUN_TRAINING-__UNSET__}"
  local o_smoke_test_required="${SMOKE_TEST_REQUIRED-__UNSET__}"
  local o_confirm_offline="${CONFIRM_OFFLINE-__UNSET__}"
  local o_offline_assert_mode="${OFFLINE_ASSERT_MODE-__UNSET__}"
  local o_offline_probe_host="${OFFLINE_PROBE_HOST-__UNSET__}"
  local o_offline_probe_url="${OFFLINE_PROBE_URL-__UNSET__}"
  local o_min_train_samples="${MIN_TRAIN_SAMPLES-__UNSET__}"
  local o_min_val_samples="${MIN_VAL_SAMPLES-__UNSET__}"
  local o_base_model_dir="${BASE_MODEL_DIR-__UNSET__}"
  local o_min_free_gb="${MIN_FREE_GB-__UNSET__}"

  if [[ ! -f "$RUNTIME_ENV" ]]; then
    log INFO "runtime.env not found; creating from example"
    cp "$RUNTIME_ENV_EXAMPLE" "$RUNTIME_ENV"
  fi
  # shellcheck disable=SC1090
  source "$RUNTIME_ENV"

  if [[ "$o_run_training" != "__UNSET__" ]]; then RUN_TRAINING="$o_run_training"; fi
  if [[ "$o_smoke_test_required" != "__UNSET__" ]]; then SMOKE_TEST_REQUIRED="$o_smoke_test_required"; fi
  if [[ "$o_confirm_offline" != "__UNSET__" ]]; then CONFIRM_OFFLINE="$o_confirm_offline"; fi
  if [[ "$o_offline_assert_mode" != "__UNSET__" ]]; then OFFLINE_ASSERT_MODE="$o_offline_assert_mode"; fi
  if [[ "$o_offline_probe_host" != "__UNSET__" ]]; then OFFLINE_PROBE_HOST="$o_offline_probe_host"; fi
  if [[ "$o_offline_probe_url" != "__UNSET__" ]]; then OFFLINE_PROBE_URL="$o_offline_probe_url"; fi
  if [[ "$o_min_train_samples" != "__UNSET__" ]]; then MIN_TRAIN_SAMPLES="$o_min_train_samples"; fi
  if [[ "$o_min_val_samples" != "__UNSET__" ]]; then MIN_VAL_SAMPLES="$o_min_val_samples"; fi
  if [[ "$o_base_model_dir" != "__UNSET__" ]]; then BASE_MODEL_DIR="$o_base_model_dir"; fi
  if [[ "$o_min_free_gb" != "__UNSET__" ]]; then MIN_FREE_GB="$o_min_free_gb"; fi
}

require_file() {
  local file="$1"
  [[ -f "$file" ]] || fail "required file missing: $file (place input files under $INPUT_DIR)" 10
}

require_dir_nonempty() {
  local dir="$1"
  [[ -d "$dir" ]] || fail "required dir missing: $dir" 11
  [[ -n "$(ls -A "$dir" 2>/dev/null)" ]] || fail "required dir empty: $dir" 12
}

resolve_path() {
  local value="$1"
  if [[ "$value" = /* ]]; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "$QUICKSTART_DIR/$value"
  fi
}

bool_true() {
  local v="${1:-}"
  [[ "${v,,}" == "true" || "${v}" == "1" || "${v,,}" == "yes" ]]
}

confirm_offline() {
  local mode="${CONFIRM_OFFLINE:-ASK}"
  if [[ "${mode^^}" == "YES" ]]; then
    log INFO "offline confirmation accepted via CONFIRM_OFFLINE=YES"
    return 0
  fi
  if [[ "${mode^^}" != "ASK" ]]; then
    fail "invalid CONFIRM_OFFLINE value: $mode (expected ASK|YES)" 13
  fi
  printf '\nDisconnect from the internet now, then type YES to continue: '
  read -r answer
  [[ "${answer^^}" == "YES" ]] || fail "offline confirmation not acknowledged" 14
}

main() {
  parse_args "$@"
  mkdir -p "$LOGS_DIR" "$OUT_DIR"

  exec > >(tee -a "$LOGS_DIR/bootstrap.log") 2>&1

  log INFO "starting quickstart bootstrap"
  log INFO "root_dir=$ROOT_DIR"
  log INFO "quickstart_dir=$QUICKSTART_DIR"
  log INFO "debug=$DEBUG dry_run=$DRY_RUN"

  ensure_runtime_env

  local min_free_gb="${MIN_FREE_GB:-20}"
  local probe_host="${OFFLINE_PROBE_HOST:-example.com}"
  local probe_url="${OFFLINE_PROBE_URL:-https://example.com}"
  local offline_mode="${OFFLINE_ASSERT_MODE:-strict}"
  local base_model_dir
  base_model_dir="$(resolve_path "${BASE_MODEL_DIR:-models/base}")"
  local chunk_words="${ANALYSIS_CHUNK_WORDS:-1200}"
  local chunk_overlap="${ANALYSIS_CHUNK_OVERLAP_WORDS:-120}"

  log INFO "input_dir=$INPUT_DIR"
  log INFO "out_dir=$OUT_DIR"
  log INFO "logs_dir=$LOGS_DIR"
  log INFO "base_model_dir=$base_model_dir"
  log INFO "chunk_words=$chunk_words chunk_overlap=$chunk_overlap"
  log INFO "input_dir_listing=$(ls -1 "$INPUT_DIR" 2>/dev/null | tr '\n' ' ' || true)"

  run_cmd "preflight" python3 "$SCRIPTS_DIR/preflight_checks.py" \
    --logs-dir "$LOGS_DIR" \
    --min-free-gb "$min_free_gb" \
    --offline-assert-mode none

  if [[ "${SMOKE_TEST_REQUIRED:-true}" == "true" ]]; then
    run_cmd "smoke-test" python3 "$SCRIPTS_DIR/smoke_test_mocked.py" \
      --scripts-dir "$SCRIPTS_DIR" \
      --logs-dir "$LOGS_DIR" \
      --out-dir "$OUT_DIR"
    if [[ -f "$OUT_DIR/smoke_conversations.jsonl" ]]; then
      run_cmd "cache-redacted-smoke" python3 "$SCRIPTS_DIR/make_redacted_cache.py" \
        --conversations "$OUT_DIR/smoke_conversations.jsonl" \
        --out-cache "$OUT_DIR/smoke_redacted_cache.json"
    fi
  else
    log INFO "SMOKE_TEST_REQUIRED=false, skipping smoke test"
  fi

  confirm_offline

  run_cmd "offline-assert" python3 "$SCRIPTS_DIR/preflight_checks.py" \
    --logs-dir "$LOGS_DIR" \
    --min-free-gb "$min_free_gb" \
    --offline-assert-mode "$offline_mode" \
    --offline-probe-host "$probe_host" \
    --offline-probe-url "$probe_url" \
    --check-offline

  local db_path="$INPUT_DIR/db.sqlite"
  local config_path="$INPUT_DIR/config.json"
  local key_file_path="$INPUT_DIR/key.txt"
  local raw_path="$OUT_DIR/raw_messages.jsonl"
  local convo_path="$OUT_DIR/conversations.jsonl"
  local train_path="$OUT_DIR/train.jsonl"
  local val_path="$OUT_DIR/val.jsonl"
  local cache_path="$OUT_DIR/redacted_cache.json"
  local redaction_report="$LOGS_DIR/redaction_report.json"
  local profile_path="$CONFIG_DIR/profile.yaml"
  local debug_args=()
  local extract_args=()
  if [[ "$DEBUG" == "true" ]]; then
    debug_args+=(--debug)
  fi

  log INFO "db_path=$db_path exists=$([[ -f "$db_path" ]] && echo true || echo false)"
  log INFO "config_path=$config_path exists=$([[ -f "$config_path" ]] && echo true || echo false)"
  log INFO "key_file_path=$key_file_path exists=$([[ -f "$key_file_path" ]] && echo true || echo false)"
  require_file "$db_path"
  require_file "$profile_path"

  if [[ ! -f "$key_file_path" && ! -f "$config_path" ]]; then
    fail "missing key source: provide $key_file_path or legacy $config_path" 17
  fi

  extract_args=(--db "$db_path" --out "$raw_path")
  if [[ -f "$config_path" ]]; then
    extract_args+=(--config "$config_path")
  fi
  if [[ -f "$key_file_path" ]]; then
    extract_args+=(--key-file "$key_file_path")
  fi

  run_cmd "extract" python3 "$SCRIPTS_DIR/extract_signal.py" \
    "${extract_args[@]}" \
    "${debug_args[@]}"

  run_cmd "parse-redact" python3 "$SCRIPTS_DIR/parse_and_redact.py" \
    --raw-jsonl "$raw_path" \
    --out-conversations "$convo_path" \
    --redaction-report "$redaction_report" \
    "${debug_args[@]}"

  local min_words=5
  if command -v python3 >/dev/null 2>&1; then
    min_words="$(PROFILE_PATH="$profile_path" python3 - <<'PY'
from pathlib import Path
import yaml
p = Path(Path.cwd() / Path(__import__('os').environ["PROFILE_PATH"]))
if not p.exists():
    print(5); raise SystemExit
cfg = yaml.safe_load(p.read_text()) or {}
print((cfg.get("filters") or {}).get("min_words_per_target", 5))
PY
)"
  fi

  run_cmd "prepare-training" python3 "$SCRIPTS_DIR/prepare_training.py" \
    --conversations "$convo_path" \
    --train-out "$train_path" \
    --val-out "$val_path" \
    --min-words "$min_words" \
    "${debug_args[@]}"

  run_cmd "cache-redacted" python3 "$SCRIPTS_DIR/make_redacted_cache.py" \
    --conversations "$convo_path" \
    --out-cache "$cache_path"

  run_cmd "analysis-chunks" python3 "$SCRIPTS_DIR/export_analysis_chunks.py" \
    --conversations "$convo_path" \
    --chunks-jsonl "$OUT_DIR/analysis_chunks.jsonl" \
    --combined-txt "$OUT_DIR/analysis_combined.txt" \
    --chunk-words "$chunk_words" \
    --overlap-words "$chunk_overlap"

  run_cmd "analysis-html" python3 "$SCRIPTS_DIR/build_analysis_html.py" \
    --conversations "$convo_path" \
    --redaction-report "$redaction_report" \
    --out-html "$OUT_DIR/analysis.html"

  local min_train="${MIN_TRAIN_SAMPLES:-100}"
  local min_val="${MIN_VAL_SAMPLES:-10}"
  local train_lines
  local val_lines
  train_lines="$(wc -l < "$train_path" | tr -d ' ')"
  val_lines="$(wc -l < "$val_path" | tr -d ' ')"
  log INFO "sample-counts train=$train_lines val=$val_lines"

  if bool_true "${RUN_TRAINING:-false}"; then
    (( train_lines >= min_train )) || fail "train sample count below threshold ($min_train)" 15
    (( val_lines >= min_val )) || fail "val sample count below threshold ($min_val)" 16
    require_dir_nonempty "$base_model_dir"
    run_cmd "training" bash "$SCRIPTS_DIR/run_training.sh" \
      "$train_path" \
      "$val_path" \
      "$base_model_dir" \
      "$LOGS_DIR/training.log"
  else
    if (( train_lines < min_train || val_lines < min_val )); then
      log INFO "training thresholds not met, but continuing because RUN_TRAINING=false"
    fi
    log INFO "RUN_TRAINING=false; skipping training stage"
  fi

  log INFO "bootstrap complete"
  log INFO "artifacts:"
  log INFO "- $raw_path"
  log INFO "- $convo_path"
  log INFO "- $train_path"
  log INFO "- $val_path"
  log INFO "- $cache_path"
  log INFO "- $OUT_DIR/analysis_chunks.jsonl"
  log INFO "- $OUT_DIR/analysis_combined.txt"
  log INFO "- $OUT_DIR/analysis.html"
  log INFO "- $LOGS_DIR/smoke_test_report.json"
  log INFO "- $OUT_DIR/smoke_redacted_cache.json"
  log INFO "- $redaction_report"
  log INFO "done: anonymized outputs ready for external model analysis"
}

main "$@"
