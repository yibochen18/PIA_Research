"""Offline sweep over (sigma, K, layer set, view, chunk prefix length) for rag_docid_attack.py.

For each cell and each noise draw t, the attacker's score for candidate c is
    S_c = sum a_c - 2 sigma sum b_c,t       (sums over the selected views/layers)
and it guesses argmin_c over the first K candidates (BM25 rank order; index 0 is
the retrieved chunk). We report:
    doc-ID accuracy  = P(argmin == 0)                        (chance = 1/K)
    span token acc   = positional token match between the guessed chunk and the
                       true chunk over the first n tokens   (the retrieved-span
                       part of prompt recovery)
"""

import argparse
import glob
import json
import os

import numpy as np
import torch


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", default="results/rag_docid")
    p.add_argument("--data", default="data/rag/rag_data.pt")
    p.add_argument("--sigmas", type=float, nargs="+",
                   default=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000])
    p.add_argument("--ks", type=int, nargs="+", default=[2, 10, 100])
    p.add_argument("--sigma-mode", choices=["global", "rms"], default="global",
                   help="rms: noise std at (view, layer) = ratio * RMS (Part 5c); --sigmas are then ratios.")
    p.add_argument("--rms-file", default="results/rms_llama7b.json")
    p.add_argument("--tag", default="", help="Suffix for the output files.")
    return p.parse_args()


def main():
    args = parse()
    data = torch.load(args.data)
    chunks = data["chunks"]
    files = sorted(glob.glob(os.path.join(args.result_dir, "per_query", "q*.pt")))
    Q = [torch.load(f) for f in files]
    lengths = Q[0]["lengths"]
    nl = Q[0]["a"].shape[2]
    P = len(lengths)
    sig = torch.tensor(args.sigmas, dtype=torch.float64)
    # Gaussian ML with per-(view, layer) std s_vl = ratio * rms_vl:
    #   argmin sum (a - 2 s_vl b) / s_vl^2  ==  argmin sum a / rms^2 - 2 ratio sum b / rms
    if args.sigma_mode == "rms":
        rms = json.load(open(args.rms_file))
        rms = torch.tensor([rms["rms_up_in"], rms["rms_down_in"]], dtype=torch.float64)   # [2, nl]
        wa, wb = rms.pow(-2), rms.pow(-1)
    else:
        wa = wb = torch.ones(2, nl, dtype=torch.float64)

    views = {"up_in": [0], "down_in": [1], "both": [0, 1]}
    q8 = nl // 4
    layer_sets = {"all": list(range(nl))}
    for s in range(0, nl, q8):
        layer_sets[f"L{s}-{s + q8 - 1}"] = list(range(s, s + q8))
    for l in (0, nl // 2, nl - 1):
        layer_sets[f"L{l}"] = [l]

    def cell(view, lset, p_idx, K):
        """Returns (doc acc [S], span token acc [S]) averaged over queries and draws."""
        acc = torch.zeros(len(sig), dtype=torch.float64)
        tok = torch.zeros(len(sig), dtype=torch.float64)
        n = lengths[p_idx]
        for q in Q:
            vi = views[view]
            a = (q["a"][:K][:, vi][:, :, lset, p_idx].double()
                 * wa[vi][:, lset]).sum((1, 2))                                             # [K]
            b = (q["b"][:K][:, vi][:, :, lset, p_idx].double()
                 * wb[vi][:, lset, None]).sum((1, 2))                                       # [K, T]
            S = a[None, :, None] - 2 * sig[:, None, None] * b[None]                         # [S, K, T]
            # Candidates sharing the true chunk's first n tokens (e.g. the same header) have
            # bit-identical activations, so their scores tie exactly. Break ties uniformly
            # at random, i.e. split the credit, instead of letting argmin favour index 0.
            ties = (S == S.min(1, keepdim=True).values).double()                           # [S, K, T]
            w = ties / ties.sum(1, keepdim=True)
            acc += w[:, 0].mean(1)
            cand = torch.tensor(q["candidates"][:K])
            true = chunks[cand[0], :n]
            match = (chunks[cand][:, :n] == true).double().mean(1)                         # [K]
            tok += (w * match[None, :, None]).sum(1).mean(1)
        return (acc / len(Q)).tolist(), (tok / len(Q)).tolist()

    full = P - 1
    res = {"sigma_mode": args.sigma_mode, "n_queries": len(Q), "lengths": lengths, "sigmas": args.sigmas, "tables": {}}
    T = res["tables"]
    T["K"] = {K: cell("both", layer_sets["all"], full, K) for K in args.ks}
    Kmax = max(args.ks)
    T["layers"] = {name: cell("both", ls, full, Kmax) for name, ls in layer_sets.items()}
    T["views"] = {v: cell(v, layer_sets["all"], full, Kmax) for v in views}
    T["length"] = {n: cell("both", layer_sets["all"], i, Kmax) for i, n in enumerate(lengths)}
    T["length_L0-7"] = {n: cell("both", layer_sets[f"L0-{q8 - 1}"], i, Kmax) for i, n in enumerate(lengths)}

    # Self-residual sanity: true candidate's own a (victim vs attacker forward), vs nearest decoy.
    self_a = np.mean([q["a"][0, :, :, full].sum().item() for q in Q])
    near_a = np.mean([q["a"][1:, :, :, full].sum((1, 2)).min().item() for q in Q])
    res["self_residual_a"] = self_a
    res["nearest_decoy_a"] = near_a
    # Baseline token match if the attacker guesses a random decoy (prior-free floor).
    res["span_tok_random_decoy"] = float(np.mean([
        (chunks[torch.tensor(q["candidates"][1:])] == chunks[q["candidates"][0]]).double().mean().item()
        for q in Q]))

    with open(os.path.join(args.result_dir, f"results{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=2)

    pre = "r=" if args.sigma_mode == "rms" else "s="
    hdr = f"{'':22s}" + "".join(f"{(pre + format(s, 'g')):>9s}" for s in args.sigmas)
    lines = [f"Corpus-aware doc-ID attack on the GPU's masked FFN views | {len(Q)} queries | "
             f"chunk {lengths[-1]} tokens | {nl} layers | sigma mode {args.sigma_mode}"
             + (" (r = noise std / per-layer RMS)" if args.sigma_mode == "rms" else ""),
             f"pooled ||D||^2: true candidate self-residual {self_a:.3g} vs nearest decoy {near_a:.3g}",
             f"span token acc of a random decoy (floor): {res['span_tok_random_decoy']:.3f}", ""]

    def table(title, rows, which=0, fmt=str):
        lines.append(f"== {title} ==")
        lines.append(hdr)
        for k, v in rows.items():
            lines.append(f"{fmt(k):22s}" + "".join(f"{x:9.3f}" for x in v[which]))
        lines.append("")

    table("doc-ID accuracy vs K (both views, all layers, full chunk)", T["K"], fmt=lambda k: f"K={k}")
    table("span token accuracy vs K", T["K"], which=1, fmt=lambda k: f"K={k}")
    table(f"doc-ID accuracy by observed layers (K={Kmax})", T["layers"])
    table(f"doc-ID accuracy by view (K={Kmax}, all layers)", T["views"])
    table(f"doc-ID accuracy by chunk tokens observed (K={Kmax}, all layers)", T["length"], fmt=lambda n: f"n={n}")
    table(f"doc-ID accuracy by chunk tokens observed (K={Kmax}, layers 0-{q8 - 1})", T["length_L0-7"],
          fmt=lambda n: f"n={n}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.result_dir, f"SUMMARY{args.tag}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
