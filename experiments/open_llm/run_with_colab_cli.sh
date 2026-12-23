#!/usr/bin/env bash
# End-to-End Google Colab Execution Script via `google-colab-cli` (`colab`).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_TYPE="A100"
MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"
SEEDS="42,43,44,45,46"
STEPS="500"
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
    echo "[CF-ACA Colab] Releasing all active Colab runtimes to prevent idle CCU burn..."
    "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" stop --all || true
    echo "[CF-ACA Colab] Post-teardown CCU balance & active assignment verification:"
    "$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" usage || true
  fi
}
trap cleanup EXIT

echo "[CF-ACA Colab] 0/5 Pre-flight CCU balance check:"
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" usage

echo "[CF-ACA Colab] 1/5 Preparing Colab GPU runtime (preferred=$GPU_TYPE, session=$SESSION_NAME)..."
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

echo "[CF-ACA Colab] 2/5 Syncing CF-ACA source & counterfactual dataset to /content/cf_aca..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<'PY'
import pathlib, torch
print("Colab CUDA available:", torch.cuda.is_available(), "GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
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

echo "[CF-ACA Colab] 3/5 Running PyTorch TinyMockCausalLM smoke check on Colab VM..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<'PY'
import importlib.util, subprocess
missing = [pkg for pkg in ("transformers", "accelerate", "sentencepiece") if importlib.util.find_spec(pkg) is None]
if missing:
    subprocess.run(["pip", "install", "-q", *missing], check=True)
p = subprocess.Popen(
    ["python3", "-u", "/content/cf_aca/experiments/open_llm/train_and_eval_open_llm.py", "--smoke-test-tiny-torch"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
if p.wait() != 0:
    raise RuntimeError("Smoke test failed")
PY

echo "[CF-ACA Colab] 4/5 Running Open-LLM ($MODEL_NAME) 5-Variant x 5-Seed Training + 12-Point ATG Sweep + Official PotemkinBenchmark Direct Eval..."
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" exec --timeout 0 -s "$SESSION_NAME" <<PY
import subprocess
cmd = [
    "python3",
    "-u",
    "/content/cf_aca/experiments/open_llm/train_and_eval_open_llm.py",
    "--model", "${MODEL_NAME}",
    "--seeds", "${SEEDS}",
    "--steps", "${STEPS}",
    "--max-gen-edit-items", "24",
    "--atg-rank-sweep", "1,2,4,8,16,32",
    "--benchmark-dir", "/content/PotemkinBenchmark",
    "--auto-clone-benchmark",
    "--checkpoint-dir", "/content/cf_aca/checkpoints/open_llm",
    "--output-dir", "/content/cf_aca/experiments/results/open_llm",
]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"Training/evaluation exited with code {rc}")
PY

echo "[CF-ACA Colab] 5/5 Downloading verified evaluation results back to local repository..."
mkdir -p "$REPO_ROOT/experiments/results/open_llm"
"$COLAB_BIN" "${COLAB_GLOBAL_ARGS[@]}" download -s "$SESSION_NAME" \
  /content/cf_aca/experiments/results/open_llm/open_llm_potemkin_results.json \
  "$REPO_ROOT/experiments/results/open_llm/open_llm_potemkin_results.json"

echo "[CF-ACA Colab] Done! Results saved to experiments/results/open_llm/open_llm_potemkin_results.json"
