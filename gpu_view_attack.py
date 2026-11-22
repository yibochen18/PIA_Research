"""Candidate-discrimination attack on the GPU's view of the TEE-masked FFN.

Threat model (see docs/EXPERIMENTS.md): the honest-but-curious GPU runs
gate/up_proj and down_proj on masked inputs and can read its own memory. At
every layer l it therefore sees

    up_in[l]   = LN_post(h_mid[l]) + r1      r1 ~ N(0, sigma^2 I_4096)
    down_in[l] = Z_act[l]          + r2      r2 ~ N(0, sigma^2 I_11008)

(its outputs W.(Z + r) are computable from these, so they add nothing). The
noise is isotropic, so the maximum-likelihood decision between candidate
tokens is plain nearest-neighbour in squared L2, summed over whatever views
the attacker pools.

The attack here is deliberately STRONGER than a realistic one, so a failure
is a meaningful security signal and a success is an upper bound on sigma:
  * oracle prefix: at position j the attacker is given the true tokens < j
    (PIA's greedy calibration assumes the same thing);
  * small candidate set: LM top-K given the true prefix, union the K
    nearest tokens in embedding space (hard negatives), union the true token.
For each position we forward every candidate once, record its clean
activations at all layers, then for every sigma add a fresh mask to the
TRUE token's activations and check whether the true token is still the
closest candidate. All sigmas reuse the same clean activations, so the sweep
is cheap.

Rows reported (token accuracy = fraction of positions where the true token
wins, BOS excluded):
  up_in   L{l}     single view, one layer
  down_in L{l}     single view, one layer
  up_in   pooled   sum of distances over all layers
  down_in pooled
  all     pooled   both views, all layers (the ML attacker on the full GPU view)
  all     MAP      the same plus the LM log-prior  (Bayes-optimal over candidates)
  prior only       LM top-1 among candidates, no activation (sigma -> infinity
                   floor for the MAP row)
  old: block_out L{N} + W_down r (Mahalanobis)
                   the view the earlier sweep (tee.py / run_sigma_sweep.sh)
                   simulated, for continuity with those numbers
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from dataset import Dataset
from invert import get_model
from tee import noise_whitening_matrix


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--dataset-path", default="skytrax-reviews-dataset/data/airline.csv")
    p.add_argument("--dataset-type", default="github")
    p.add_argument("--dataset-len", type=int, default=25)
    p.add_argument("--max-tokens", type=int, default=64,
                   help="Truncate each prompt to this many tokens (incl. BOS).")
    p.add_argument("--k-lm", type=int, default=32)
    p.add_argument("--k-emb", type=int, default=32)
    p.add_argument("--sigmas", type=float, nargs="+",
                   default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    p.add_argument("--report-layers", type=int, nargs="+", default=[0, 1, 8, 16, 24, 31])
    p.add_argument("--slice-widths", type=int, nargs="*", default=[2, 4, 8],
                   help="Petals-style participant slices: ML attacker pooling both views over every "
                        "non-overlapping block of this many contiguous layers.")
    p.add_argument("--old-view-layer", type=int, default=24,
                   help="Layer for the 'old' block-output view (matches --num-invert-layers of the earlier sweep).")
    p.add_argument("--sigma-mode", choices=["global", "rms"], default="global",
                   help="global: every layer/view uses noise std = sigma. rms: std = sigma * RMS of that "
                        "layer/view (from --rms-file), i.e. --sigmas are noise-to-signal ratios.")
    p.add_argument("--rms-file", default="results/rms_llama7b.json",
                   help="Per-layer RMS from calibrate_rms.py (used with --sigma-mode rms).")
    p.add_argument("--trials", type=int, default=3, help="Independent mask draws per (sigma, position).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="results/gpu_view")
    return p.parse_args()


class Capture:
    """Forward hooks that record the GPU-visible tensors at every layer.

    up_in   = input to mlp.up_proj   (== input to gate_proj; LN output)
    down_in = input to mlp.down_proj (SwiGLU output Z_act)
    block   = output of decoder layer `old_layer` (residual stream)
    When `last_only` is set, only the final position is kept (candidate passes).
    """

    def __init__(self, model, old_layer, dev):
        self.dev = dev
        self.last_only = False
        self.up, self.down, self.block = {}, {}, None
        self.handles = []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.mlp.up_proj.register_forward_pre_hook(self._pre(self.up, i)))
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._pre(self.down, i)))
        self.handles.append(model.model.layers[old_layer].register_forward_hook(self._block_hook))

    def _sel(self, t):
        t = t[:, -1] if self.last_only else t
        return t.detach().to(self.dev, torch.float32)

    def _pre(self, store, i):
        def hook(module, args):
            store[i] = self._sel(args[0])
        return hook

    def _block_hook(self, module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        self.block = self._sel(out)

    def stacked(self):
        n = len(self.up)
        return (torch.stack([self.up[i] for i in range(n)], dim=-2),      # [..., L, 4096]
                torch.stack([self.down[i] for i in range(n)], dim=-2),    # [..., L, 11008]
                self.block)                                               # [..., 4096]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0")

    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = len(model.model.layers)
    cap = Capture(model, args.old_view_layer, dev)

    emb = model.model.get_input_embeddings().weight.detach().to(dev, torch.float32)
    emb_n = F.normalize(emb, dim=-1)
    W_down_old = model.model.layers[args.old_view_layer].mlp.down_proj.weight.detach().to(dev, torch.float32)
    # Whitening for Sigma = W W^T (sigma factored out; argmin is scale-invariant).
    M_old = noise_whitening_matrix(model, args.old_view_layer, sigma=1.0, device=dev).float()

    data = Dataset(args.dataset_path, args.dataset_type).get_data()[:args.dataset_len]

    rows = ([f"up_in L{l}" for l in args.report_layers]
            + [f"down_in L{l}" for l in args.report_layers]
            + ["up_in pooled", "down_in pooled", "all pooled (ML)", "all pooled (MAP)",
               f"old: block_out L{args.old_view_layer} + W_down r (Mahalanobis)"])
    correct = {r: {s: 0 for s in args.sigmas} for r in rows}

    slices = [(w, a, a + w) for w in args.slice_widths for a in range(0, n_layers - w + 1, w)]
    slice_mat = torch.zeros(n_layers, max(len(slices), 1), device=dev)
    for k, (w, a, b) in enumerate(slices):
        slice_mat[a:b, k] = 1.0
    slice_hits = {s: torch.zeros(slice_mat.shape[1], dtype=torch.long, device=dev) for s in args.sigmas}
    prior_correct = 0
    n_trials_total = 0
    n_positions = 0
    rms_up = torch.zeros(n_layers, device=dev)
    rms_down = torch.zeros(n_layers, device=dev)
    n_cand_total = 0
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    if args.sigma_mode == "rms":
        with open(args.rms_file) as f:
            rms_cal = json.load(f)
        base_up = torch.tensor(rms_cal["rms_up_in"], device=dev)
        base_dn = torch.tensor(rms_cal["rms_down_in"], device=dev)
    else:
        base_up = torch.ones(n_layers, device=dev)
        base_dn = torch.ones(n_layers, device=dev)
    t0 = time.time()

    with torch.no_grad():
        for pi, prompt in enumerate(data):
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0][:args.max_tokens].to(model.device)
            L = ids.shape[0]

            # True-sequence pass: next-token log-probs for the oracle-prefix LM candidates.
            cap.last_only = False
            logits = model(input_ids=ids.unsqueeze(0)).logits[0].float()      # [L, V]
            logp = F.log_softmax(logits, dim=-1).to(dev)
            up_all, down_all, _ = cap.stacked()                                # [1, L, nl, d]
            rms_up += up_all[0, 1:].pow(2).mean(dim=-1).sqrt().mean(dim=0)
            rms_down += down_all[0, 1:].pow(2).mean(dim=-1).sqrt().mean(dim=0)

            cap.last_only = True
            for j in range(1, L):
                true_tok = int(ids[j])
                lm_top = torch.topk(logp[j - 1], args.k_lm).indices
                emb_top = torch.topk(emb_n @ emb_n[true_tok], args.k_emb + 1).indices
                cands = torch.unique(torch.cat([torch.tensor([true_tok], device=dev), lm_top, emb_top]))
                t_idx = int((cands == true_tok).nonzero()[0])
                C = cands.shape[0]
                n_cand_total += C

                batch = torch.cat([ids[:j].unsqueeze(0).expand(C, -1), cands.to(model.device).unsqueeze(1)], dim=1)
                model.model(input_ids=batch)                                   # base model only; hooks capture
                up_c, down_c, blk_c = cap.stacked()                            # [C, nl, 4096], [C, nl, 11008], [C, 4096]
                prior = logp[j - 1, cands]                                     # [C]

                if int(torch.argmax(prior)) == t_idx:
                    prior_correct += 1
                n_positions += 1

                for s in args.sigmas:
                    sig_up = s * base_up                                       # [nl] noise std per layer
                    sig_dn = s * base_dn
                    for _ in range(args.trials):
                        obs_up = up_c[t_idx] + sig_up[:, None] * torch.randn(up_c.shape[1:], device=dev, generator=gen)
                        obs_dn = down_c[t_idx] + sig_dn[:, None] * torch.randn(down_c.shape[1:], device=dev, generator=gen)
                        # Gaussian log-likelihood: squared distance / sigma_l^2 per layer and view,
                        # so pooling weights each view by its own noise level (ML-correct).
                        d_up = (up_c - obs_up).pow(2).sum(-1) / sig_up.pow(2)  # [C, nl]
                        d_dn = (down_c - obs_dn).pow(2).sum(-1) / sig_dn.pow(2)

                        def hit(score):                                        # lower = better
                            return int(torch.argmin(score)) == t_idx

                        for l in args.report_layers:
                            correct[f"up_in L{l}"][s] += hit(d_up[:, l])
                            correct[f"down_in L{l}"][s] += hit(d_dn[:, l])
                        correct["up_in pooled"][s] += hit(d_up.sum(1))
                        correct["down_in pooled"][s] += hit(d_dn.sum(1))
                        d_all = d_up.sum(1) + d_dn.sum(1)
                        correct["all pooled (ML)"][s] += hit(d_all)
                        correct["all pooled (MAP)"][s] += hit(d_all / 2 - prior)

                        # Slices: one argmin per slice, vectorized; summed on GPU.
                        d_layer = d_up + d_dn                                  # [C, nl]
                        d_sl = d_layer @ slice_mat                             # [C, n_slices]
                        slice_hits[s] += (d_sl.argmin(dim=0) == t_idx).long()

                        r = sig_dn[args.old_view_layer] * torch.randn(W_down_old.shape[1], device=dev, generator=gen)
                        obs_blk = blk_c[t_idx] + W_down_old @ r
                        d_old = ((blk_c - obs_blk) @ M_old.T).pow(2).sum(-1)
                        correct[rows[-1]][s] += hit(d_old)

            n_trials_total = n_positions * args.trials
            el = time.time() - t0
            print(f"[{pi + 1}/{len(data)}] {L} tokens, {n_positions} positions so far, "
                  f"avg {n_cand_total / n_positions:.1f} candidates, {el / 60:.1f} min", flush=True)

    for h in cap.handles:
        h.remove()

    n_prompts = len(data)
    acc = {r: {str(s): correct[r][s] / n_trials_total for s in args.sigmas} for r in rows}
    result = {
        "args": vars(args),
        "n_positions": n_positions,
        "avg_candidates": n_cand_total / n_positions,
        "chance": n_positions / n_cand_total,
        "prior_only_acc": prior_correct / n_positions,
        "rms_up_in": (rms_up / n_prompts).tolist(),
        "rms_down_in": (rms_down / n_prompts).tolist(),
        "acc": acc,
        "slices": [{"width": w, "start": a, "end": b,
                    "acc": {str(s): slice_hits[s][k].item() / n_trials_total for s in args.sigmas}}
                   for k, (w, a, b) in enumerate(slices)],
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    lines = [
        "GPU-view candidate-discrimination attack (oracle prefix; token accuracy)"
        + (" | sigma = noise/RMS ratio per layer (--sigma-mode rms)" if args.sigma_mode == "rms" else ""),
        f"model {args.base_model_name} | {n_prompts} prompts x <= {args.max_tokens} tokens | "
        f"{n_positions} positions x {args.trials} mask draws | avg {result['avg_candidates']:.1f} candidates "
        f"(chance ~{result['chance']:.3f}) | LM prior only: {result['prior_only_acc']:.3f}",
        "",
        f"{'view':52s}" + "".join(f"{('s=' + format(s, 'g')):>9s}" for s in args.sigmas),
    ]
    for r in rows:
        lines.append(f"{r:52s}" + "".join(f"{acc[r][str(s)]:9.3f}" for s in args.sigmas))
    if slices:
        lines += ["", "Participant slices (ML, both views pooled over layers [a, b)):"]
        for sl in result["slices"]:
            name = f"slice w={sl['width']} L{sl['start']}-{sl['end'] - 1}"
            lines.append(f"{name:52s}" + "".join(f"{sl['acc'][str(s)]:9.3f}" for s in args.sigmas))
        for w in args.slice_widths:
            ws = [sl for sl in result["slices"] if sl["width"] == w]
            for agg, fn in (("worst-case (max)", max), ("mean", lambda v: sum(v) / len(v))):
                name = f"slice w={w} {agg} over {len(ws)} slices"
                lines.append(f"{name:52s}" + "".join(
                    f"{fn([sl['acc'][str(s)] for sl in ws]):9.3f}" for s in args.sigmas))
    lines += ["", "Per-layer RMS of the clean tensor (to read sigma as an SNR):"]
    for l in args.report_layers:
        lines.append(f"  L{l:<3d} up_in {result['rms_up_in'][l]:8.4f}   down_in {result['rms_down_in'][l]:8.4f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.output_dir, "SUMMARY.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
