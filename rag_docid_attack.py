"""Corpus-aware document identification from the GPU's masked FFN views.

Setting (docs/EXPERIMENTS.md, Part 7). The prompt is
    [BOS] head <retrieved chunk, L tokens> mid <query> tail
Causal attention makes the chunk's activations independent of the query, so the
attacker can recompute every candidate chunk's clean activations exactly. At
every layer l the GPU sees, for each chunk position,
    up_in[l]   = Z1 + r1,  r1 ~ N(0, s^2 I_4096)
    down_in[l] = Z2 + r2,  r2 ~ N(0, s^2 I_11008)
with fresh noise at every crossing. Under isotropic Gaussian noise the ML
decision among K candidates is the minimum pooled squared L2 distance.

Cheap sweep over sigma. With observation O = Z_t + s*u (u unit Gaussian) and
D_c = Z_c - Z_t:
    ||Z_c - O||^2 = ||D_c||^2 - 2 s <D_c, u> + s^2 ||u||^2
The last term is the same for every candidate, so it drops out of the argmin.
For each query we therefore record, per candidate, per view, per layer and
per prefix length n of the chunk:
    a = sum_{pos < n} ||D_c||^2        b_t = sum_{pos < n} <D_c, u_t>
for T noise draws u_t shared across candidates. Any (sigma, K, layer set, view
set, length) cell is then score_c = sum a - 2 s sum b_t, computed offline by
analyze_docid.py. One forward pass per candidate covers the whole sweep.

The victim's activations Z_t come from the FULL prompt (with the query). The
candidates' come from the attacker's own forward passes over [BOS] head <chunk>.
So the true candidate's D is a small numeric residual (batching and fp16), not
exactly 0, as it would be in practice.
"""

import argparse
import json
import os
import time

import torch

from build_rag_data import prompt_ids
from invert import get_model

VIEWS = ("up_in", "down_in")


class DocCapture:
    def __init__(self, model, n_trials, lengths):
        self.n_layers = len(model.model.layers)
        self.T = n_trials
        self.lengths = torch.tensor(lengths) - 1           # cumsum indices
        self.mode = None                                    # "victim" | "score"
        self.span = None                                    # (start, end) of the chunk
        self.Zt = {}                                        # (v, l) -> [L, d] fp32
        self.noise = {}                                     # (v, l) -> [T, L, d] fp16
        self.a = {}                                         # (v, l) -> [B, P]
        self.b = {}                                         # (v, l) -> [B, P, T]
        self.handles = []
        for l, layer in enumerate(model.model.layers):
            self.handles.append(layer.mlp.up_proj.register_forward_pre_hook(self._hook(0, l)))
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._hook(1, l)))

    def new_query(self, gen_seed):
        self.Zt, self.noise = {}, {}
        self.gen_seed = gen_seed

    def _hook(self, v, l):
        def hook(module, args):
            s, e = self.span
            x = args[0][:, s:e].float()                                     # [B, L, d]
            if self.mode == "victim":
                self.Zt[(v, l)] = x[0].clone()
                g = torch.Generator(device=x.device).manual_seed(self.gen_seed * 1009 + v * 101 + l)
                self.noise[(v, l)] = torch.randn((self.T,) + x.shape[1:], generator=g,
                                                 device=x.device).half()
            else:
                D = x - self.Zt[(v, l)]                                     # [B, L, d]
                a = D.pow(2).sum(-1).double().cumsum(1)                     # [B, L]
                b = torch.einsum("bld,tld->blt", D, self.noise[(v, l)].float()).double().cumsum(1)
                idx = self.lengths.to(x.device)
                self.a[(v, l)] = a[:, idx].cpu()                            # [B, P]
                self.b[(v, l)] = b[:, idx].cpu()                            # [B, P, T]
        return hook

    def gather(self):
        a = torch.stack([torch.stack([self.a[(v, l)] for l in range(self.n_layers)], 1)
                         for v in range(2)], 1)                             # [B, 2, nl, P]
        b = torch.stack([torch.stack([self.b[(v, l)] for l in range(self.n_layers)], 1)
                         for v in range(2)], 1)                             # [B, 2, nl, P, T]
        return a, b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--data", default="data/rag/rag_data.pt")
    p.add_argument("--n-queries", type=int, default=200)
    p.add_argument("--k-max", type=int, default=100)
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates-file", default=None,
                   help="JSON {candidates: [[true, decoy, ...], ...]} from rag_fullcorpus_scan.py "
                        "(stage 2 of the full-corpus attack, 9e). Overrides the BM25 shortlist; "
                        "--k-max is then ignored.")
    p.add_argument("--output-dir", default="results/rag_docid")
    args = p.parse_args()
    out_q = os.path.join(args.output_dir, "per_query")
    os.makedirs(out_q, exist_ok=True)

    data = torch.load(args.data)
    L = data["chunk_len"]
    lengths = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if n < L] + [L]

    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    cap = DocCapture(model, args.trials, lengths)
    dev0 = model.model.embed_tokens.weight.device

    queries = data["queries"][:args.n_queries]
    override = None
    if args.candidates_file:
        with open(args.candidates_file) as f:
            override = json.load(f)["candidates"]
        queries = queries[:len(override)]
    t0 = time.time()
    with torch.no_grad():
        for qi, q in enumerate(queries):
            path = os.path.join(out_q, f"q{qi:04d}.pt")
            if os.path.exists(path):
                continue
            cands = override[qi] if override else q["candidates"][:args.k_max]
            assert cands[0] == q["true_chunk"]

            # Victim: the full RAG prompt. Records Z_t on the chunk span and draws the masks.
            ids, start = prompt_ids(data, q["true_chunk"], q["query_ids"])
            cap.span = (start, start + L)
            cap.mode = "victim"
            cap.new_query(args.seed * 100003 + qi)
            model.model(input_ids=torch.tensor([ids], device=dev0))

            # Attacker: one forward per candidate chunk (no query), all the same length.
            cap.mode = "score"
            A, B = [], []
            for i in range(0, len(cands), args.batch):
                batch = torch.tensor([prompt_ids(data, c)[0] for c in cands[i:i + args.batch]], device=dev0)
                model.model(input_ids=batch)
                a, b = cap.gather()
                A.append(a)
                B.append(b)
            A, B = torch.cat(A), torch.cat(B)                        # [K, 2, nl, P], [K, 2, nl, P, T]
            torch.save({"a": A.float(), "b": B.float(), "candidates": cands,
                        "lengths": lengths, "query": q["query"]}, path)

            el = time.time() - t0
            print(f"[{qi + 1}/{len(queries)}] self-residual a0={A[0].sum():.3g}  "
                  f"nearest decoy a={A[1:, :, :, -1].sum((1, 2)).min():.3g}  {el / 60:.1f} min", flush=True)

    for h in cap.handles:
        h.remove()
    torch.save({"args": vars(args), "lengths": lengths, "n_layers": cap.n_layers},
               os.path.join(args.output_dir, "meta.pt"))
    print("done")


if __name__ == "__main__":
    main()
