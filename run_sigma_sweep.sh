#!/usr/bin/env bash
# Sigma sweep for the TEE defense across 3 attacker types.
#
# Run in the background:
#   nohup ./run_sigma_sweep.sh > logs/sweep-$(date +%Y%m%d-%H%M%S).log 2>&1 &
#
# Tail progress:
#   tail -f logs/sweep-*.log
#
# Each cell writes pickles to results/sweep/<name>/, runs get_nerr.py to
# extract per-cell keyword.json, then misc.py to compute metrics.txt.
# The aggregate table goes to results/sweep/SUMMARY.txt at the end.

set -u  # error on undefined vars; deliberately no -e so one cell failing
        # doesn't abort the whole sweep.

BASE_MODEL="huggyllama/llama-7b"
DATASET="skytrax-reviews-dataset/data/airline.csv"
DATASET_TYPE="github"
DATASET_LEN=25
NUM_LAYERS=24
SIGMAS=(0.1 0.3 1.0 3.0 10.0)

OUTROOT="results/sweep"
mkdir -p "${OUTROOT}"

SHARED_INVERT_ARGS=(
  --base-model-name "${BASE_MODEL}"
  --dataset-path "${DATASET}"
  --dataset-type "${DATASET_TYPE}"
  --dataset-len "${DATASET_LEN}"
  --num-invert-layers "${NUM_LAYERS}"
)

run_cell () {
  # $1 = cell name, $2... = extra invert.py args
  local name="$1"; shift
  local outdir="${OUTROOT}/${name}"
  local keywords="${outdir}/keywords.json"

  if [[ -f "${outdir}/metrics.txt" ]]; then
    echo "[skip] ${name} already has metrics.txt"
    return 0
  fi

  echo
  echo "=== [$(date '+%H:%M:%S')] running cell: ${name} ==="
  mkdir -p "${outdir}"

  python invert.py "${SHARED_INVERT_ARGS[@]}" "$@" --output-dir "${outdir}" \
    || { echo "[FAIL] invert.py crashed for ${name}"; return 1; }

  echo "--- extracting NER keywords for ${name} ---"
  python get_nerr.py \
    --pickle-dir "${outdir}" \
    --keyword-json "${keywords}" \
    --output-file "${outdir}/full_keywords.txt" \
    || { echo "[FAIL] get_nerr.py crashed for ${name}"; return 1; }

  echo "--- evaluating ${name} ---"
  python misc.py \
    --pickle-dir "${outdir}" \
    --tokenizer "${BASE_MODEL}" \
    --keyword-json "${keywords}" \
    | tee "${outdir}/metrics.txt"
}

# Baseline (no defense) — flat reference line in the final plot.
run_cell "baseline"

# Sweep cells: 2 attackers × 5 sigmas = 10 cells.
for sigma in "${SIGMAS[@]}"; do
  run_cell "naive-sigma${sigma}" \
    --tee --tee-sigma "${sigma}"

  run_cell "fulladaptive-sigma${sigma}" \
    --tee --tee-sigma "${sigma}" \
    --adaptive-attacker --whiten-discretization
done

# Aggregate results into one table.
SUMMARY="${OUTROOT}/SUMMARY.txt"
{
  echo "Sigma sweep summary"
  echo "Model: ${BASE_MODEL}   Dataset: ${DATASET} (${DATASET_LEN} prompts)"
  echo "Inverted layers: ${NUM_LAYERS}"
  echo
  printf "%-40s %12s %12s %12s\n" "cell" "token_acc" "bleu4" "nerr"
  printf -- "----------------------------------------------------------------------------------\n"
  for d in "${OUTROOT}"/*/; do
    name=$(basename "${d}")
    metrics="${d}metrics.txt"
    [[ -f "${metrics}" ]] || continue
    ta=$(grep -oP 'Token Accuracy:\s*\K[0-9.]+' "${metrics}" | head -1)
    bl=$(grep -oP 'BLEU-4:\s*\K[0-9.]+' "${metrics}" | head -1)
    ne=$(grep -oP 'NERR:\s*\K[0-9.]+' "${metrics}" | head -1)
    printf "%-40s %12s %12s %12s\n" "${name}" "${ta:-?}" "${bl:-?}" "${ne:-?}"
  done
} | tee "${SUMMARY}"

echo
echo "=== [$(date '+%H:%M:%S')] DONE — summary at ${SUMMARY} ==="
