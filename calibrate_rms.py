"""Measure the per-layer RMS of the two GPU-visible FFN tensors.

up_in[l]   = input to mlp.up_proj / gate_proj   (post-attention LayerNorm output)
down_in[l] = input to mlp.down_proj             (SwiGLU output)

RMS = sqrt(mean over coordinates of x^2), averaged over non-BOS positions and
prompts. Uses Skytrax prompts disjoint from the attack set [0:25] and the
utility set [100:150]. The output feeds `--sigma-mode rms` in
gpu_view_attack.py and utility_check.py, where noise std per layer =
ratio * RMS.
"""

import argparse
import json
import os

import torch

from dataset import Dataset
from gpu_view_attack import Capture
from invert import get_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--dataset-path", default="skytrax-reviews-dataset/data/airline.csv")
    p.add_argument("--dataset-type", default="github")
    p.add_argument("--start", type=int, default=200)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--output", default="results/rms_llama7b.json")
    args = p.parse_args()

    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    dev = torch.device("cuda:0")
    cap = Capture(model, old_layer=0, dev=dev)
    n_layers = len(model.model.layers)

    data = Dataset(args.dataset_path, args.dataset_type).get_data()
    texts = [str(t) for t in data[args.start:args.start + args.n]]
    sq_up = torch.zeros(n_layers, device=dev)
    sq_dn = torch.zeros(n_layers, device=dev)
    n_pos = 0
    with torch.no_grad():
        for t in texts:
            ids = tokenizer(t, return_tensors="pt")["input_ids"][:, :args.max_tokens].to(model.device)
            model.model(input_ids=ids)
            up, dn, _ = cap.stacked()                                  # [1, L, nl, d]
            # Per-position RMS, then averaged (same definition as gpu_view_attack.py).
            sq_up += up[0, 1:].pow(2).mean(-1).sqrt().sum(0)
            sq_dn += dn[0, 1:].pow(2).mean(-1).sqrt().sum(0)
            n_pos += ids.shape[1] - 1

    out = {"model": args.base_model_name, "texts": f"[{args.start}:{args.start + args.n}]",
           "n_positions": n_pos,
           "rms_up_in": (sq_up / n_pos).tolist(), "rms_down_in": (sq_dn / n_pos).tolist()}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    for l in range(n_layers):
        print(f"L{l:<3d} up_in {out['rms_up_in'][l]:.4f}  down_in {out['rms_down_in'][l]:.4f}")


if __name__ == "__main__":
    main()
