#!/bin/bash
# Part 9e, stages 2 + analysis. Waits for stage 1 (rag_fullcorpus_scan.py) to write scan.pt.
set -e
cd "$(dirname "$0")"
M=/home/yibochen/.cache/huggingface/hub/models--huggyllama--llama-7b/snapshots/4782ad278652c7c71b72204d462d6d01eaaf7549/
while [ ! -f results/rag_fullcorpus/candidates.json ]; do sleep 30; done
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 llama/bin/python rag_docid_attack.py --base-model-name $M \
  --candidates-file results/rag_fullcorpus/candidates.json --output-dir results/rag_fullcorpus/stage2
llama/bin/python analyze_fullcorpus.py
