#!/usr/bin/env bash
# Run StegaCL experiments step-by-step or end-to-end (Linux/macOS).
set -euo pipefail

DATASET="cifar10"
STAGE=""
DATA_ROOT="./data"
INIT_FTL=""
METHODS="stegacl,badnets_c,blended_c,lc_eps8"
ARCHS="resnet18,vgg19_bn"
RATES=""
EPS_LIST=""
DOWNLOAD=0
SMOKE=0
PYTHON_EXE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --init-ftl) INIT_FTL="$2"; shift 2 ;;
    --methods) METHODS="$2"; shift 2 ;;
    --archs) ARCHS="$2"; shift 2 ;;
    --rates) RATES="$2"; shift 2 ;;
    --eps-list) EPS_LIST="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    --smoke-test) SMOKE=1; shift ;;
    --python) PYTHON_EXE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./run_pipeline.sh [--dataset cifar10|gtsrb] [--stage 0..6|all|smoke] [--data-root DIR] [--init-ftl PATH] [--download] [--smoke-test]"
      exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [[ -z "$PYTHON_EXE" ]]; then
  if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_EXE="$REPO_ROOT/.venv/bin/python"
  else
    PYTHON_EXE="python3"
  fi
fi

if [[ -z "$STAGE" ]]; then
  echo "=== StegaCL Reproducible Pipeline Menu ==="
  echo "Dataset : $DATASET"
  echo "DataRoot: $DATA_ROOT"
  echo "Python  : $PYTHON_EXE"
  echo ""
  echo "  0     : Stage 0 - Verify triggers/splits & prepare dataset"
  echo "  1     : Stage 1 - Train clean VGG-19-BN surrogate"
  echo "  2     : Stage 2 - SPL diagnostic & representation probes"
  echo "  3     : Stage 3 - Adapt HiNet INN-FTL + learnable trigger"
  echo "  4     : Stage 4 - Train clean-label victim classifiers"
  echo "  5     : Stage 5 - Held-out test (OOF) evaluation & trigger recovery"
  echo "  6     : Stage 6 - Run 4-family defense suite"
  echo "  all   : Run full pipeline sequentially (Stages 0 -> 6)"
  echo "  smoke : Run fast end-to-end smoke test (CIFAR-10 + GTSRB)"
  read -r -p "Select stage [0/1/2/3/4/5/6/all/smoke]: " STAGE
fi

CFG="configs/cifar10_stegacl.yaml"
[[ "$DATASET" == "gtsrb" ]] && CFG="configs/gtsrb_stegacl.yaml"
OUT_BASE="$REPO_ROOT/outputs/$DATASET"
SURR_CKPT="$OUT_BASE/stage1_surrogate/best_val_surrogate.pth"
FTL_CKPT="$OUT_BASE/stage3_adapted_ftl/best_val_adapted_ftl.pt"
VIC_DIR="$OUT_BASE/stage4_victims"

SMOKE_FLAG=()
[[ "$SMOKE" -eq 1 ]] && SMOKE_FLAG=(--smoke-test)

run_stage() {
  local s="$1"
  case "$s" in
    0)
      local args=(scripts/stage0_prepare_data.py --dataset "$DATASET" --data-root "$DATA_ROOT")
      [[ "$DOWNLOAD" -eq 1 ]] && args+=(--download)
      "$PYTHON_EXE" "${args[@]}" ;;
    1)
      "$PYTHON_EXE" scripts/stage1_train_surrogate.py --config "$CFG" --data-root "$DATA_ROOT" --out-dir "$OUT_BASE/stage1_surrogate" "${SMOKE_FLAG[@]}" ;;
    2)
      local args=(scripts/stage2_spl_diagnostic.py --config "$CFG" --data-root "$DATA_ROOT" --surrogate-ckpt "$SURR_CKPT" --out-dir "$OUT_BASE/stage2_spl_diagnostic" "${SMOKE_FLAG[@]}")
      [[ -n "$INIT_FTL" ]] && args+=(--init-ftl "$INIT_FTL")
      "$PYTHON_EXE" "${args[@]}" ;;
    3)
      local args=(scripts/stage3_adapt_generator.py --config "$CFG" --data-root "$DATA_ROOT" --surrogate-ckpt "$SURR_CKPT" --out-dir "$OUT_BASE/stage3_adapted_ftl" "${SMOKE_FLAG[@]}")
      [[ -n "$INIT_FTL" ]] && args+=(--init-ftl "$INIT_FTL")
      "$PYTHON_EXE" "${args[@]}" ;;
    4)
      local m_use="$METHODS"
      [[ "$DATASET" == "gtsrb" ]] && m_use="stegacl"
      local args=(scripts/stage4_train_victims.py --config "$CFG" --data-root "$DATA_ROOT" --surrogate-ckpt "$SURR_CKPT" --ftl-ckpt "$FTL_CKPT" --methods "$m_use" --archs "$ARCHS" --out-dir "$VIC_DIR" "${SMOKE_FLAG[@]}")
      [[ -n "$RATES" ]] && args+=(--rates "$RATES")
      [[ -n "$EPS_LIST" ]] && args+=(--eps-list "$EPS_LIST")
      "$PYTHON_EXE" "${args[@]}" ;;
    5)
      "$PYTHON_EXE" scripts/stage5_evaluate_oof.py --config "$CFG" --data-root "$DATA_ROOT" --victims-dir "$VIC_DIR" --out-dir "$OUT_BASE/stage5_oof" "${SMOKE_FLAG[@]}" ;;
    6)
      "$PYTHON_EXE" scripts/stage6_run_defenses.py --config "$CFG" --data-root "$DATA_ROOT" --surrogate-ckpt "$SURR_CKPT" --victims-dir "$VIC_DIR" --out-dir "$OUT_BASE/stage6_defenses" "${SMOKE_FLAG[@]}" ;;
    *)
      echo "Unknown stage '$s'. Valid values: 0, 1, 2, 3, 4, 5, 6, all, smoke"
      exit 1 ;;
  esac
}

if [[ "$STAGE" == "smoke" ]]; then
  "$PYTHON_EXE" scripts/smoke_test.py --data-root "$DATA_ROOT"
elif [[ "$STAGE" == "all" ]]; then
  for s in 0 1 2 3 4 5 6; do
    run_stage "$s"
  done
else
  run_stage "$STAGE"
fi

echo ""
echo "[COMPLETE] StegaCL stage '$STAGE' finished."

