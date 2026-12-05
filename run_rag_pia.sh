#!/usr/bin/env bash
# Part 9g: the ORIGINAL PIA attack (invert.py, from scratch, no true tokens) on the RAG prompts
# with natural questions. Same cells as Experiment 1 (Part 4): layer-24 view;
#   naive    = original PIA unchanged (cosine loss), attacking the noisy view
#   adaptive = PIA modified to know the noise (Mahalanobis loss + discretization);
# mask std = ratio x RMS(down_in, layer 24) so it is on the same scale as 9a-9g.
set -u
M=/home/yibochen/.cache/huggingface/hub/models--huggyllama--llama-7b/snapshots/4782ad278652c7c71b72204d462d6d01eaaf7549/
export HF_HUB_OFFLINE=1
OUT=results/rag_pia
RMS24=$(llama/bin/python -c "import json;print(json.load(open('results/rms_llama7b.json'))['rms_down_in'][24])")
ARGS=(--base-model-name $M --dataset-path data/rag_natural/invert_prompts.json --dataset-type local
      --dataset-len 10 --num-invert-layers 24)
mkdir -p $OUT
run () {
  local name=$1; shift
  local n=$(ls $OUT/$name/*.pkl 2>/dev/null | wc -l)
  if [[ $n -ge 10 ]]; then echo "[skip] $name"; return; fi
  mkdir -p $OUT/$name; echo "=== $(date +%H:%M) $name ==="
  llama/bin/python invert.py "${ARGS[@]}" "$@" --output-dir $OUT/$name
}
run baseline
# Trimmed (decision 2026-11-26): a sanity check only. Does PIA work on RAG prompts undefended,
# and does the unchanged original PIA fail at ratio 10, as in Part 4?
s=$(llama/bin/python -c "print(10*$RMS24)")
run naive-r10 --tee --tee-sigma $s
llama/bin/python analyze_rag_pia.py
