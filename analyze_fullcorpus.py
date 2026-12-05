"""Full-corpus doc-ID accuracy (Part 9e): the attacker scores the true chunk against ALL N chunks.

Inputs:
  results/rag_fullcorpus/scan.pt            stage 1: noise-free ||Z_c - Z_t||^2 for every chunk
  results/rag_fullcorpus/stage2/per_query   stage 2: rag_docid_attack.py on each query's nearest
                                            chunks (per layer set) + its BM25 shortlist
  results/rag_docid/per_query               the BM25 top-100 shortlist run (9a), same queries

Per layer set and ratio r (per-layer sigma = r x RMS, ML attacker, both views, full chunk):
  shortlist   accuracy against the BM25 top-100 (9a), on the same queries
  near-set    exact Monte Carlo against the stage-2 set (true + several hundred nearest chunks)
  tail bound  sum over the chunks NOT simulated of Phi(-||D_c||_w / (2r)), the union bound on the
              probability that any of them beats the true chunk (ignores the true chunk's own tiny
              residual), averaged over queries
  full >=     near-set - tail bound: a lower bound on accuracy against the whole corpus
"""

import argparse
import json
import math
import os

import torch


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--scan", default="results/rag_fullcorpus/scan.pt")
    p.add_argument("--stage2", default="results/rag_fullcorpus/stage2/per_query")
    p.add_argument("--shortlist", default="results/rag_docid/per_query")
    p.add_argument("--rms-file", default="results/rms_llama7b.json")
    p.add_argument("--ratios", type=float, nargs="+", default=[10, 30, 100, 300, 1000, 3000, 10000])
    p.add_argument("--out", default="results/rag_fullcorpus")
    return p.parse_args()


def mc_acc(q, lset, wa, wb, ratios, K=None):
    """Tie-aware ML accuracy over the candidates in a rag_docid_attack per-query file."""
    a = (q["a"][:K][:, :, lset, -1].double() * wa[:, lset]).sum((1, 2))            # [K]
    b = (q["b"][:K][:, :, lset, -1].double() * wb[:, lset, None]).sum((1, 2))      # [K, T]
    r = torch.tensor(ratios, dtype=torch.float64)
    S = a[None, :, None] - 2 * r[:, None, None] * b[None]                          # [R, K, T]
    ties = (S == S.min(1, keepdim=True).values).double()
    return (ties[:, 0] / ties.sum(1)).mean(1)                                       # [R]


def main():
    args = parse()
    scan = torch.load(args.scan)
    A, sets, cands = scan["A"], scan["layer_sets"], scan["candidates"]
    Q, N = A.shape[0], A.shape[1]
    rms = json.load(open(args.rms_file))
    rms = torch.tensor([rms["rms_up_in"], rms["rms_down_in"]], dtype=torch.float64)
    wa, wb = rms.pow(-2), rms.pow(-1)
    R = len(args.ratios)
    Phi = lambda z: 0.5 * torch.erfc(-z / math.sqrt(2))

    res = {"n_queries": Q, "corpus_size": N, "ratios": args.ratios, "sets": {}}
    lines = [f"Full-corpus doc-ID attack | {Q} queries x {N} chunks | per-layer sigma (r = noise std / RMS) | "
             f"ML, both views, full 128-token chunk",
             f"stage-2 simulated set per query: mean {sum(map(len, cands)) / Q:.0f} chunks", ""]
    hdr = f"{'':26s}" + "".join(f"{('r=' + format(x, 'g')):>9s}" for x in args.ratios)
    for name, ls in sets.items():
        short = torch.zeros(R, dtype=torch.float64)
        near = torch.zeros(R, dtype=torch.float64)
        tail = torch.zeros(R, dtype=torch.float64)
        gap = []
        for qi in range(Q):
            s2 = torch.load(os.path.join(args.stage2, f"q{qi:04d}.pt"))
            sl = torch.load(os.path.join(args.shortlist, f"q{qi:04d}.pt"))
            assert s2["candidates"] == cands[qi]
            near += mc_acc(s2, ls, wa, wb, args.ratios)
            short += mc_acc(sl, ls, wa, wb, args.ratios, K=100)
            d = (A[qi][:, :, ls].double() * wa[:, ls]).sum((1, 2)).sqrt()             # [N] weighted dist
            mask = torch.ones(N, dtype=torch.bool)
            mask[torch.tensor(cands[qi])] = False
            for i, r in enumerate(args.ratios):
                tail[i] += Phi(-d[mask] / (2 * r)).sum().clamp(max=1.0)
            t = scan["true_chunks"][qi]
            d_dec = d.clone()
            d_dec[t] = float("inf")
            bm = torch.tensor(sl["candidates"][1:100])
            gap.append((d_dec.min() / d_dec[bm].min()).item())               # <1: corpus has a closer decoy
        short, near, tail = short / Q, near / Q, tail / Q
        full = (near - tail).clamp(min=0)
        res["sets"][name] = {"shortlist_K100": short.tolist(), "near_set": near.tolist(),
                             "tail_bound": tail.tolist(), "full_lower_bound": full.tolist(),
                             "nearest_decoy_ratio_corpus_vs_bm25": sum(gap) / Q,
                             "true_rank_noise_free_max": max(scan["true_rank_noise_free"][name])}
        lines += [f"== layers {name} | true chunk is the noise-free nearest in "
                  f"{sum(x == 0 for x in scan['true_rank_noise_free'][name])}/{Q} queries | "
                  f"nearest decoy in corpus / nearest in BM25 top-100: {sum(gap) / Q:.3f} ==", hdr]
        for k, v in (("BM25 shortlist (K=100)", short), ("near set (simulated)", near),
                     ("tail union bound", tail), ("full corpus (>=)", full)):
            lines.append(f"{k:26s}" + "".join(f"{x:9.3f}" for x in v.tolist()))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=2)
    open(os.path.join(args.out, "SUMMARY.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
