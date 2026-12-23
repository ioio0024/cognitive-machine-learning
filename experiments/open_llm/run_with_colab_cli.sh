#!/usr/bin/env bash
# End-to-End Google Colab Execution Script via `google-colab-cli` (`colab`).
#
# Designed so EITHER the user OR Gemini (from macOS Connected Folder sandbox) can launch,
# monitor, checkpoint, download results, and cleanly tear down the Colab GPU VM.
#
# Usage (only run when ready to start Colab GPU experiments):
#   bash experiments/open_llm/run_with_colab_cli.sh --gpu A100 --model Qwen/Qwen2.5-1.5B-Instruct
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_TYPE="A100"
MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"
SEEDS="42,43,44"
STEPS="400"
SESSION_NAME="cf-aca-nmdtu"
KEEP_VM="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --session) SESSION_NAME="$2"; shift 2 ;;
    --keep) KEEP_VM="1"; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# Locate `colab` binary (repo-local `.colab-venv` or Homebrew/PATH)
if [[ -x "$REPO_ROOT/.colab-venv/bin/colab" ]]; then
  COLAB_BIN="$REPO_ROOT/.colab-venv/bin/colab"
elif command -v colab >/dev/null 2>&1; then
  COLAB_BIN="$(command -v colab)"
else
  echo "ERROR: google-colab-cli ('colab') not found. Install into .colab-venv or PATH first." >&2
  exit 1
fi

# Shared session config & optional ADC credentials inside Connected Folder so Gemini sandbox can operate seamlessly
AUTH_DIR="$REPO_ROOT/.colab-auth"
mkdir -p "$AUTH_DIR"
SESSION_CFG="$AUTH_DIR/sessions.json"

COLAB_GLOBAL_ARGS=(--config "$SESSION_CFG")
if [[ -f "$AUTH_DIR/adc.json" ]]; then
  export GOOGLE_APPLICATION_CREDENTIALS="$AUTH_DIR/adc.json"
  COLAB_GLOBAL_ARGS+=(--auth=adc)
fi

cleanup() {
  if [[ "$KEEP_VM" == "0" ]]; then
    echo "[CF-ACA Colab] Releasing Colab runtime '$SESSION_NAME' to avoid idle CCU burn..."
    "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" stop -s "$SESSION_NAME" || true
  fi
}
trap cleanup EXIT

echo "[CF-ACA Colab] 1/5 Provisioning Colab GPU runtime ($GPU_TYPE, session=$SESSION_NAME)..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" new -s "$SESSION_NAME" --gpu "$GPU_TYPE"

echo "[CF-ACA Colab] 2/5 Syncing CF-ACA source & counterfactual dataset to /content/cf_aca..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec -s "$SESSION_NAME" <<'PY'
import pathlib
for sub in ("experiments/open_llm", "experiments/data", "experiments/results/open_llm"):
    pathlib.Path(f"/content/cf_aca/{sub}").mkdir(parents=True, exist_ok=True)
PY

"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/models.py /content/cf_aca/experiments/models.py
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/nl_dataset_loader.py /content/cf_aca/experiments/nl_dataset_loader.py
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/data/curated_potemkin_counterfactuals.jsonl /content/cf_aca/experiments/data/curated_potemkin_counterfactuals.jsonl
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/data/generated_potemkin_nl_dataset.jsonl /content/cf_aca/experiments/data/generated_potemkin_nl_dataset.jsonl
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/open_llm/__init__.py /content/cf_aca/experiments/open_llm/__init__.py
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/open_llm/nmdtu_llm_adapter.py /content/cf_aca/experiments/open_llm/nmdtu_llm_adapter.py
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/open_llm/potemkin_benchmark_eval.py /content/cf_aca/experiments/open_llm/potemkin_benchmark_eval.py
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" \
  experiments/open_llm/train_and_eval_open_llm.py /content/cf_aca/experiments/open_llm/train_and_eval_open_llm.py

echo "[CF-ACA Colab] 3/5 Installing lightweight runtime deps & running PyTorch TinyMockCausalLM smoke check..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" install -s "$SESSION_NAME" transformers accelerate sentencepiece
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec -s "$SESSION_NAME" <<'PY'
import subprocess
subprocess.run(
    ["python3", "/content/cf_aca/experiments/open_llm/train_and_eval_open_llm.py", "--smoke-test-tiny-torch"],
    check=True,
)
PY

echo "[CF-ACA Colab] 4/5 Running Open-LLM ($MODEL_NAME) 5-Variant Multi-Seed Training + Official PotemkinBenchmark Direct Eval..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec -s "$SESSION_NAME" <<PY
import subprocess
subprocess.run(
    [
        "python3",
        "/content/cf_aca/experiments/open_llm/train_and_eval_open_llm.py",
        "--model", "${MODEL_NAME}",
        "--seeds", "${SEEDS}",
        "--steps", "${STEPS}",
        "--benchmark-dir", "/content/PotemkinBenchmark",
        "--auto-clone-benchmark",
        "--checkpoint-dir", "/content/cf_aca/checkpoints/open_llm",
        "--output-dir", "/content/cf_aca/experiments/results/open_llm",
    ],
    check=True,
)
PY

echo "[CF-ACA Colab] 5/5 Downloading verified evaluation results back to local repository..."
mkdir -p "$REPO_ROOT/experiments/results/open_llm"
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" download -s "$SESSION_NAME" \
  /content/cf_aca/experiments/results/open_llm/open_llm_potemkin_results.json \
  "$REPO_ROOT/experiments/results/open_llm/open_llm_potemkin_results.json"

echo "[CF-ACA Colab] Done! Results saved to experiments/results/open_llm/open_llm_potemkin_results.json"
