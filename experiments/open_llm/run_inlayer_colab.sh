#!/usr/bin/env bash
# Phase-2C Google Colab Runner: In-Layer Transformer 4th-Order NMDTU + Top-4 Attention LoRA
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_TYPE="A100"
MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"
SEEDS="42,43,44"
STEPS="240"
BATCH_SIZE="12"
TOP_LAYERS="4"
LORA_RANK="8"
INLAYER_RANK="16"
SESSION_NAME="cf-aca-inlayer"
KEEP_VM="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --top-layers) TOP_LAYERS="$2"; shift 2 ;;
    --lora-rank) LORA_RANK="$2"; shift 2 ;;
    --inlayer-rank) INLAYER_RANK="$2"; shift 2 ;;
    --session) SESSION_NAME="$2"; shift 2 ;;
    --keep) KEEP_VM="1"; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -x "$REPO_ROOT/.colab-venv/bin/colab" ]]; then
  COLAB_BIN="$REPO_ROOT/.colab-venv/bin/colab"
elif command -v colab >/dev/null 2>&1; then
  COLAB_BIN="$(command -v colab)"
else
  echo "ERROR: google-colab-cli ('colab') not found." >&2
  exit 1
fi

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
    echo "[Phase2C Colab] Releasing all active Colab runtimes to prevent idle CCU burn..."
    "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" stop --all || true
    echo "[Phase2C Colab] Post-teardown CCU balance & active assignment verification:"
    "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" usage || true
  fi
}
trap cleanup EXIT

echo "[Phase2C Colab] 0/5 Pre-flight CCU balance check:"
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" usage

echo "[Phase2C Colab] 1/5 Allocating Colab GPU runtime (preferred=$GPU_TYPE, session=$SESSION_NAME)..."
if "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" status -s "$SESSION_NAME" >/dev/null 2>&1; then
  echo "  -> Reusing warm session '$SESSION_NAME' (restarting kernel cleanly)..."
  "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" restart-kernel -s "$SESSION_NAME"
else
  ALLOCATED="0"
  for CANDIDATE_GPU in "$GPU_TYPE" L4 T4; do
    echo "  -> Attempting GPU tier: $CANDIDATE_GPU ..."
    if COLAB_CLI_ASSIGN_RETRIES=0 "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" new -s "$SESSION_NAME" --gpu "$CANDIDATE_GPU"; then
      ALLOCATED="1"
      echo "  -> Successfully allocated GPU: $CANDIDATE_GPU"
      break
    fi
  done
  if [[ "$ALLOCATED" == "0" ]]; then
    echo "ERROR: Could not allocate a Colab GPU runtime." >&2
    exit 1
  fi
fi

echo "[Phase2C Colab] 2/5 Syncing CF-ACA Phase-2C source & counterfactual dataset to /content/cf_aca..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<'PY'
import pathlib, torch
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
print("Colab CUDA available:", torch.cuda.is_available(), "GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "SM:", cap, flush=True)
for sub in ("experiments/open_llm", "experiments/data", "experiments/results/open_llm"):
    pathlib.Path(f"/content/cf_aca/{sub}").mkdir(parents=True, exist_ok=True)
PY

for FILE in \
  experiments/models.py \
  experiments/nl_dataset_loader.py \
  experiments/data/curated_potemkin_counterfactuals.jsonl \
  experiments/data/generated_potemkin_nl_dataset.jsonl \
  experiments/open_llm/__init__.py \
  experiments/open_llm/nmdtu_llm_adapter.py \
  experiments/open_llm/potemkin_benchmark_eval.py \
  experiments/open_llm/train_and_eval_open_llm.py \
  experiments/open_llm/inlayer_nmdtu_runner.py
do
  "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" upload -s "$SESSION_NAME" "$FILE" "/content/cf_aca/$FILE"
done

echo "[Phase2C Colab] 3/5 Verifying PyTorch TinyMockCausalLM 4-Variant In-Layer Smoke & Parameter Parity Check..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<'PY'
import importlib.util, subprocess
missing = [pkg for pkg in ("transformers", "accelerate", "sentencepiece") if importlib.util.find_spec(pkg) is None]
if missing:
    subprocess.run(["pip", "install", "-q", *missing], check=True)
p = subprocess.Popen(
    ["python3", "-u", "/content/cf_aca/experiments/open_llm/inlayer_nmdtu_runner.py", "--smoke-test"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
if p.wait() != 0:
    raise RuntimeError("In-Layer smoke test failed!")
PY

echo "[Phase2C Colab] 4/5 Running Phase-2C In-Layer Transformer NMDTU + Top-$TOP_LAYERS LoRA ($MODEL_NAME, seeds=$SEEDS, steps=$STEPS)..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<PY
import subprocess
cmd = [
    "python3",
    "-u",
    "/content/cf_aca/experiments/open_llm/inlayer_nmdtu_runner.py",
    "--model", "${MODEL_NAME}",
    "--seeds", "${SEEDS}",
    "--steps", "${STEPS}",
    "--batch-size", "${BATCH_SIZE}",
    "--top-layers", "${TOP_LAYERS}",
    "--lora-rank", "${LORA_RANK}",
    "--inlayer-rank", "${INLAYER_RANK}",
    "--dyadic-bits", "4",
    "--max-gen-edit-items", "24",
    "--benchmark-dir", "/content/PotemkinBenchmark",
    "--auto-clone-benchmark",
    "--checkpoint-dir", "/content/cf_aca/checkpoints/inlayer_open_llm",
    "--output-dir", "/content/cf_aca/experiments/results/open_llm",
]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"In-Layer training/evaluation exited with code {rc}")
PY

echo "[Phase2C Colab] 5/5 Downloading verified Phase-2C evaluation results to local repository..."
mkdir -p "$REPO_ROOT/experiments/results/open_llm"
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" download -s "$SESSION_NAME" \
  /content/cf_aca/experiments/results/open_llm/inlayer_nmdtu_results.json \
  "$REPO_ROOT/experiments/results/open_llm/inlayer_nmdtu_results.json"

echo "[Phase2C Colab] Done! Results saved to experiments/results/open_llm/inlayer_nmdtu_results.json"
