"""Realistic (from-scratch) token attack on RAG prompts, Part 9g.

Unlike rag_token_attack.py (9c), the attacker is NEVER given true tokens. It
beam-searches the prompt left to right from its own guesses:
  * candidates at each step: the LM's top-K next tokens given the beam's OWN
    decoded prefix, plus (if layer 0 is observed) the --k-obs tokens whose
    post-LN0 embedding is nearest to the masked up_in[0]. Both use only
    public weights and what the GPU sees; no true token is ever inserted;
  * score of a candidate = beam score + [LM log-prob] + [-d/2], where d is the
    Gaussian negative log-likelihood of the GPU's masked view at that position:
        d = sum_{l in layer set} ||up_c,l - O_up,l||^2 / s_up,l^2 + ||dn_c,l - O_dn,l||^2 / s_dn,l^2
    with per-layer sigma s = ratio x RMS (same mask model as 9a-9e). One fixed
    mask draw per prompt (the GPU sees one forward pass).
  * modes: MAP (LM + observation), ML (observation only, candidates still from
    the LM top-K), LM (no observation: language guessing alone, the baseline).
Public information the attacker IS given: the prompt template text and the
lengths (tensor shapes reveal them).

Two settings:
  corpus   the attacker has identified the retrieved document (9a/9e: 100% at
           ratio <= 300 for >= 4 layers). Prefix = template + that document;
           it decodes the user question. At ratios where doc-ID is not 100%
           this is an upper bound.
  scratch  no corpus. It decodes the 128-token document from scratch, the
           template "Question:" tokens are forced (public), then the question.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from build_rag_data import prompt_ids
from invert import get_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--data", default="data/rag_natural/rag_data.pt")
    p.add_argument("--setting", choices=["corpus", "scratch"], required=True)
    p.add_argument("--n-prompts", type=int, default=100)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--k", type=int, default=32, help="LM top-K candidates per beam per step.")
    p.add_argument("--k-obs", type=int, default=16,
                   help="Extra candidates per step from the layer-0 observation (only if layer 0 is observed).")
    p.add_argument("--ratios", type=float, nargs="+", default=[30, 100, 300, 1000])
    p.add_argument("--slices", nargs="+", default=["all", "L0-7"])
    p.add_argument("--modes", nargs="+", default=["MAP", "ML"])
    p.add_argument("--rms-file", default="results/rms_llama7b.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="results/rag_scratch")
    args = p.parse_args()
    out = os.path.join(args.output_dir, args.setting)
    os.makedirs(out, exist_ok=True)

    data = torch.load(args.data)
    L = data["chunk_len"]
    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    nl = len(model.model.layers)
    dev0 = model.model.embed_tokens.weight.device
    ldev = [next(layer.parameters()).device for layer in model.model.layers]
    cal = json.load(open(args.rms_file))
    rms_up, rms_dn = cal["rms_up_in"], cal["rms_down_in"]

    def parse_slice(s):
        if s == "all":
            return list(range(nl))
        a, b = s[1:].split("-")
        return list(range(int(a), int(b) + 1))
    slices = {s: parse_slice(s) for s in args.slices}

    store = {"up": {}, "dn": {}, "full": False}

    def mk(name, l):
        def hook(module, a):
            store[name][l] = a[0] if store["full"] else a[0][:, -1]
        return hook
    for l, layer in enumerate(model.model.layers):
        layer.mlp.up_proj.register_forward_pre_hook(mk("up", l))
        layer.mlp.down_proj.register_forward_pre_hook(mk("dn", l))

    # Layer-0 token table for observation-derived candidates: post_attention_layernorm(embedding).
    lay0 = model.model.layers[0]
    E = model.model.embed_tokens.weight.detach()
    P0 = lay0.post_attention_layernorm(E.to(ldev[0])).float()                       # [V, 4096]
    P0_sq = P0.pow(2).sum(-1)

    configs = [("LM", None, None)] + [(m, r, s) for r in args.ratios for s in args.slices for m in args.modes]

    def beam_search(prefix, steps, obs, mode, ratio, ls):
        """prefix: known token ids. steps: list of (pos, forced_tok or None). Returns best decoded ids."""
        cache = DynamicCache()
        o = model(input_ids=torch.tensor([prefix], device=dev0), past_key_values=cache, use_cache=True)
        last = o.logits[:, -1].float()
        scores = torch.zeros(1, device=last.device, dtype=torch.float64)
        toks = torch.empty((1, 0), dtype=torch.long, device=last.device)
        for pos, forced in steps:
            logp = F.log_softmax(last, -1)                                          # [nb, V]
            nb = logp.shape[0]
            dup = None
            if forced is not None:
                cand = torch.full((nb, 1), forced, device=logp.device)
            else:
                cand = torch.topk(logp, args.k, dim=-1).indices                     # [nb, K]
                if obs is not None and 0 in ls and args.k_obs > 0:
                    # Observation-derived candidates (public weights + what the GPU sees only):
                    # tokens whose layer-0 FFN input, approximated as post_LN0(embedding), is
                    # nearest to the masked up_in[0] at this position.
                    o0 = obs["up"][0][pos].to(P0.device)
                    dist = P0_sq - 2 * (P0 @ o0)
                    oc = torch.topk(-dist, args.k_obs).indices.to(cand.device)
                    cand = torch.cat([cand, oc[None].expand(nb, -1)], 1)
                    eq = cand[:, :, None] == cand[:, None, :]
                    dup = (eq & torch.ones_like(eq[0]).tril(-1)[None]).any(-1).reshape(-1)
            C = cand.shape[1]
            cache.batch_repeat_interleave(C)
            o = model(input_ids=cand.reshape(-1, 1).to(dev0), past_key_values=cache, use_cache=True)
            new = scores.repeat_interleave(C)
            if mode in ("MAP", "LM"):
                new = new + logp.gather(1, cand).reshape(-1).double()
            if mode in ("MAP", "ML"):
                d = torch.zeros(nb * C, device=dev0, dtype=torch.float64)
                for l in ls:
                    su, sd = ratio * rms_up[l], ratio * rms_dn[l]
                    du = (store["up"][l].float() - obs["up"][l][pos]).pow(2).sum(-1) / su ** 2
                    dd = (store["dn"][l].float() - obs["dn"][l][pos]).pow(2).sum(-1) / sd ** 2
                    d += (du + dd).double().to(dev0)
                new = new - d.to(new.device) / 2
            if dup is not None:
                new = new.masked_fill(dup.to(new.device), float("-inf"))
            keep =torch.topk(new, min(args.beam, new.shape[0])).indices
            cache.batch_select_indices(keep.cpu())
            scores = new[keep]
            toks = torch.cat([toks.repeat_interleave(C, 0)[keep], cand.reshape(-1, 1)[keep].to(toks.device)], 1)
            last = o.logits[keep.to(o.logits.device), -1].float()
        return toks[int(torch.argmax(scores))].tolist()

    t0 = time.time()
    with torch.no_grad():
        for pi, q in enumerate(data["queries"][:args.n_prompts]):
            path = os.path.join(out, f"p{pi:04d}.json")
            if os.path.exists(path):
                continue
            ids, start = prompt_ids(data, q["true_chunk"], q["query_ids"])
            ids = ids[:-len(data["tail_ids"])]                      # nothing after the question is decoded
            qstart = start + L + len(data["mid_ids"])
            x = torch.tensor([ids], device=dev0)

            # The GPU's view of the true prompt: clean tensors + one fixed mask draw.
            store["full"] = True
            logits = model(input_ids=x).logits[0].float()
            store["full"] = False
            obs_clean = {"up": {l: store["up"][l][0].float() for l in range(nl)},
                         "dn": {l: store["dn"][l][0].float() for l in range(nl)}}
            g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + pi)
            unit = {"up": {l: torch.randn(obs_clean["up"][l].shape, generator=g).to(ldev[l]) for l in range(nl)},
                    "dn": {l: torch.randn(obs_clean["dn"][l].shape, generator=g).to(ldev[l]) for l in range(nl)}}
            # Ceiling: fraction of positions whose true token is in the LM top-K given the TRUE prefix.
            topk_true = torch.topk(logits[:-1], args.k, -1).indices.cpu()
            covered = [(topk_true[j - 1] == ids[j]).any().item() for j in range(len(ids))]

            if args.setting == "corpus":
                prefix = ids[:qstart]
                steps = [(j, None) for j in range(qstart, len(ids))]
            else:
                prefix = ids[:start]
                steps = [(j, None) for j in range(start, start + L)] + \
                        [(j, ids[j]) for j in range(start + L, qstart)] + \
                        [(j, None) for j in range(qstart, len(ids))]
            spans = {"query": list(range(qstart, len(ids)))}
            if args.setting == "scratch":
                spans["doc"] = list(range(start, start + L))
            first = steps[0][0]

            rec = {"query": q["query"], "true_chunk": q["true_chunk"], "results": {},
                   "coverage": {sp: sum(covered[j] for j in js) / len(js) for sp, js in spans.items()}}
            for mode, ratio, sl in configs:
                if mode == "LM":
                    obs = None
                else:
                    obs = {v: {l: obs_clean[v][l] + ratio * (rms_up if v == "up" else rms_dn)[l] * unit[v][l]
                               for l in range(nl)} for v in ("up", "dn")}
                dec = beam_search(prefix, steps, obs, mode, ratio, slices.get(sl, []))
                acc = {sp: sum(dec[j - first] == ids[j] for j in js) / len(js) for sp, js in spans.items()}
                key = "LM only" if mode == "LM" else f"{mode} r={ratio:g} {sl}"
                rec["results"][key] = {"acc": acc,
                                       "decoded_query": tokenizer.decode(dec[qstart - first:])}
            json.dump(rec, open(path, "w"), indent=1)
            lm, best = rec["results"]["LM only"]["acc"]["query"], rec["results"][f"MAP r={args.ratios[0]:g} all"]["acc"]["query"]
            print(f"[{pi + 1}/{args.n_prompts}] query acc: LM-only {lm:.2f}  MAP r={args.ratios[0]:g} all {best:.2f}  "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)

    summarize(out, args)


def summarize(out, args):
    recs = [json.load(open(os.path.join(out, f))) for f in sorted(os.listdir(out)) if f.startswith("p")]
    keys = list(recs[0]["results"])
    spans = list(recs[0]["coverage"])
    res = {"n_prompts": len(recs), "args": vars(args), "spans": {}}
    lines = [f"From-scratch beam attack (beam {args.beam}, LM top-{args.k}, no true tokens given) | "
             f"setting {args.setting} | {len(recs)} natural questions | per-layer sigma = ratio x RMS", ""]
    for sp in spans:
        cov = sum(r["coverage"][sp] for r in recs) / len(recs)
        acc = {k: sum(r["results"][k]["acc"][sp] for r in recs) / len(recs) for k in keys}
        res["spans"][sp] = {"coverage_ceiling": cov, "acc": acc}
        lines.append(f"== span: {sp} | ceiling (true token in LM top-{args.k} given TRUE prefix) {cov:.3f} ==")
        lines += [f"{k:24s}{v:8.3f}" for k, v in acc.items()]
        lines.append("")
    ex = recs[0]
    lines += ["Example question: " + ex["query"]] + \
             [f"  {k:22s} -> {ex['results'][k]['decoded_query']!r}" for k in keys[:1] + keys[1::len(args.modes)]]
    text = "\n".join(lines)
    print(text)
    json.dump(res, open(os.path.join(args.output_dir, f"results_{args.setting}.json"), "w"), indent=2)
    open(os.path.join(args.output_dir, f"SUMMARY_{args.setting}.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    main()
