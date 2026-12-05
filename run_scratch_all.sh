#!/usr/bin/env bash
# Part 9g chain: from-scratch attacker (corpus, then no-corpus), then original PIA. Uses both GPUs, sequential.
set -u
M=/home/yibochen/.cache/huggingface/hub/models--huggyllama--llama-7b/snapshots/4782ad278652c7c71b72204d462d6d01eaaf7549/
export HF_HUB_OFFLINE=1
llama/bin/python rag_scratch_attack.py --base-model-name $M --setting corpus --n-prompts 100 \
  --ratios 10 30 100 300 1000 --slices all L0-7 --modes MAP ML
llama/bin/python rag_scratch_attack.py --base-model-name $M --setting scratch --n-prompts 30 \
  --ratios 30 100 300 --slices all L0-7 --modes MAP
./run_rag_pia.sh
echo ALL_DONE
