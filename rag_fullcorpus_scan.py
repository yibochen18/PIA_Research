"""Stage 1 of the full-corpus attack (Part 9e): noise-free distance from every chunk to each victim.

The doc-ID attack in 9a hands the attacker a shortlist (BM25 top-K for the
query), which it could not build itself: it never sees the query. A realistic
attacker scores the true chunk against ALL N chunks in the corpus.

Under the mask, decoy c beats the true chunk (approximately, ignoring
correlations) with probability Phi(-||D_c||_w / (2 r)), where
||D_c||_w^2 = sum_{view,layer} ||Z_c - Z_t||^2 / rms_{view,layer}^2 (per-layer
sigma) and r is the ratio. Only decoys that are close in this metric matter.
So:
  stage 1 (this script): one pass over the whole corpus records
      A[q, c, view, layer] = ||Z_c - Z_t(q)||^2 over the full chunk,
      for --n-queries victims at once. Activations of a chunk do not depend on
      the query (causal attention, chunk before query), so one forward pass per
      chunk serves every victim.
  stage 2: rag_docid_attack.py --candidates-file runs the exact Monte Carlo on
      each query's nearest chunks (per layer set) plus the BM25 shortlist.
  analysis: analyze_docid.py --fullcorpus adds a union bound for the chunks
      that were not simulated.
"""

import argparse
import json
import os
import time

import torch

from build_rag_data import prompt_ids
from invert import get_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--data", default="data/rag/rag_data.pt")
    p.add_argument("--n-queries", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rms-file", default="results/rms_llama7b.json")
    p.add_argument("--n-nearest", type=int, default=200, help="Nearest chunks per layer set kept for stage 2.")
    p.add_argument("--output-dir", default="results/rag_fullcorpus")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data = torch.load(args.data)
    L = data["chunk_len"]
    N = data["chunks"].shape[0]
    queries = data["queries"][:args.n_queries]
    Q = len(queries)

    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    nl = len(model.model.layers)
    dev0 = model.model.embed_tokens.weight.device

    st = {"mode": "victim", "span": None, "qi": 0}
    Zt = {}                                     # (v, l) -> [Q, L*d] fp16 on the layer's device
    Zt_sq = {}                                  # (v, l) -> [Q] fp32
    A_batch = {}                                # (v, l) -> [B, Q]

    def mk(v, l):
        def hook(module, a):
            s, e = st["span"]
            x = a[0][:, s:e]                                                    # [B, L, d]
            if st["mode"] == "victim":
                key = (v, l)
                if key not in Zt:
                    Zt[key] = torch.empty((Q, x.shape[1] * x.shape[2]), dtype=torch.float16, device=x.device)
                Zt[key][st["qi"]] = x[0].reshape(-1).half()
            else:
                xf = x.reshape(x.shape[0], -1).float()                          # [B, L*d]
                zt = Zt[(v, l)].float()                                         # [Q, L*d]
                d2 = xf.pow(2).sum(1, keepdim=True) + Zt_sq[(v, l)][None] - 2 * xf @ zt.T
                A_batch[(v, l)] = d2.clamp_min(0).cpu()                         # [B, Q]
        return hook

    hs = []
    for l, layer in enumerate(model.model.layers):
        hs.append(layer.mlp.up_proj.register_forward_pre_hook(mk(0, l)))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(mk(1, l)))

    t0 = time.time()
    with torch.no_grad():
        # Victims: full prompts (with the query), chunk span only.
        for qi, q in enumerate(queries):
            ids, start = prompt_ids(data, q["true_chunk"], q["query_ids"])
            st.update(mode="victim", span=(start, start + L), qi=qi)
            model.model(input_ids=torch.tensor([ids], device=dev0))
        for k, z in Zt.items():
            Zt_sq[k] = z.float().pow(2).sum(1)

        # Corpus pass: every chunk once, scored against all victims.
        A = torch.empty((Q, N, 2, nl), dtype=torch.float32)
        st["mode"] = "scan"
        for i in range(0, N, args.batch):
            idx = list(range(i, min(i + args.batch, N)))
            batch = torch.tensor([prompt_ids(data, c)[0] for c in idx], device=dev0)
            model.model(input_ids=batch)
            for v in range(2):
                for l in range(nl):
                    A[:, i:i + len(idx), v, l] = A_batch[(v, l)].T
            if (i // args.batch) % 100 == 0:
                print(f"{i + len(idx)}/{N} chunks  {(time.time() - t0) / 60:.1f} min", flush=True)
    for h in hs:
        h.remove()

    # Nearest chunks per layer set (weighted by 1/rms^2, as the per-layer-sigma ML attacker does).
    rms = json.load(open(args.rms_file))
    w = torch.tensor([rms["rms_up_in"], rms["rms_down_in"]]).pow(-2)            # [2, nl]
    q8 = nl // 4
    sets = {"all": list(range(nl))}
    sets.update({f"L{s}-{s + q8 - 1}": list(range(s, s + q8)) for s in range(0, nl, q8)})
    sets.update({f"L{l}": [l] for l in (0, nl // 2, nl - 1)})
    cand_lists, true_rank = [], {k: [] for k in sets}
    for qi, q in enumerate(queries):
        keep = set(q["candidates"])
        for name, ls in sets.items():
            dist = (A[qi][:, :, ls] * w[:, ls]).sum((1, 2))                     # [N]
            order = torch.argsort(dist)
            true_rank[name].append(int((order == q["true_chunk"]).nonzero()[0]))
            keep.update(order[:args.n_nearest].tolist())
        keep.discard(q["true_chunk"])
        cand_lists.append([q["true_chunk"]] + sorted(keep))

    torch.save({"A": A, "queries": list(range(Q)), "true_chunks": [q["true_chunk"] for q in queries],
                "layer_sets": sets, "candidates": cand_lists, "true_rank_noise_free": true_rank},
               os.path.join(args.output_dir, "scan.pt"))
    json.dump({"candidates": cand_lists}, open(os.path.join(args.output_dir, "candidates.json"), "w"))
    print(f"done. noise-free true-chunk rank (0 = nearest) max over queries: "
          + ", ".join(f"{k} {max(v)}" for k, v in true_rank.items()))
    print(f"stage-2 candidate set size: mean {sum(map(len, cand_lists)) / Q:.0f}")


if __name__ == "__main__":
    main()
