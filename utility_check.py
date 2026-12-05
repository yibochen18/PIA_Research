"""Utility cost of the TEE mask in finite precision.

In exact arithmetic W.(Z + r) - W.r == W.Z, so the mask is free. On real
hardware the GPU computes W.(Z + r) in fp16, so Z's low-order bits are lost
once |r| >> |Z|, and the error grows with sigma. This script runs the full
masked forward pass (mask at every layer, both FFN crossings) and compares it
with the clean model.

Per layer, replacing LlamaMLP.forward:
    r1 ~ N(0, sigma^2 I)                       (TEE)
    g  = gate_proj(fp16(x + r1)) ; u = up_proj(fp16(x + r1))     (GPU, fp16)
    g -= W_gate r1 ; u -= W_up r1              (TEE, --tee-precision)
    z  = act(g) * u                            (TEE)
    r2 ~ N(0, sigma^2 I)
    y  = down_proj(fp16(z + r2))               (GPU, fp16)
    y -= W_down r2                             (TEE)

Metrics against the clean fp16 model, over all non-pad positions:
    ppl          perplexity on the text itself
    top1_agree   fraction of positions whose argmax next token is unchanged
    kl           mean KL(clean || masked) of the next-token distribution
"""

import argparse
import json
import math
import os
import types

import torch
import torch.nn.functional as F

from dataset import Dataset
from invert import get_model

STATE = {"sigma": 0.0, "tee_dtype": torch.float32, "gpu_dtype": torch.float16, "gen": {}, "seed": 0,
         "rms_up": None, "rms_down": None}   # per-layer RMS lists when --sigma-mode rms


def masked_mlp_forward(self, x):
    s = STATE["sigma"]
    if s <= 0:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    td = STATE["tee_dtype"]
    gens = STATE["gen"]                       # one generator per device (layers span 2 GPUs)
    if x.device not in gens:
        gens[x.device] = torch.Generator(device=x.device).manual_seed(STATE["seed"] + (x.device.index or 0))
    gen = gens[x.device]

    l = self._layer_idx
    s1 = s * STATE["rms_up"][l] if STATE["rms_up"] is not None else s
    s2 = s * STATE["rms_down"][l] if STATE["rms_down"] is not None else s

    r1 = torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=gen) * s1
    gd = STATE["gpu_dtype"]                                             # GPU matmul precision
    xm = (x.to(torch.float32) + r1).to(gd)                              # shipped to GPU
    g = F.linear(xm, self.gate_proj.weight.to(gd)).to(td) - F.linear(r1.to(td), self.gate_proj.weight.to(td))
    u = F.linear(xm, self.up_proj.weight.to(gd)).to(td) - F.linear(r1.to(td), self.up_proj.weight.to(td))
    z = self.act_fn(g) * u                                              # TEE nonlinearity

    r2 = torch.randn(z.shape, device=x.device, dtype=torch.float32, generator=gen) * s2
    zm = (z.to(torch.float32) + r2).to(gd)                              # shipped to GPU
    y = F.linear(zm, self.down_proj.weight.to(gd)).to(td) - F.linear(r2.to(td), self.down_proj.weight.to(td))
    return y.to(x.dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-name", default="huggyllama/llama-7b")
    p.add_argument("--dataset-path", default="skytrax-reviews-dataset/data/airline.csv")
    p.add_argument("--dataset-type", default="github")
    p.add_argument("--start", type=int, default=100, help="Skip the prompts used by the attacks.")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--sigmas", type=float, nargs="+",
                   default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    p.add_argument("--tee-precision", choices=["fp32", "fp16"], default="fp32",
                   help="Precision of the TEE's W.r and subtraction.")
    p.add_argument("--gpu-dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                   help="Precision of the GPU's masked matmuls (the clean reference stays the fp16 model).")
    p.add_argument("--sigma-mode", choices=["global", "rms"], default="global",
                   help="rms: noise std per layer = sigma * RMS of that layer's tensor (--rms-file).")
    p.add_argument("--rms-file", default="results/rms_llama7b.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="results/utility")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer, model = get_model(args.base_model_name)
    model.eval()
    if args.sigma_mode == "rms":
        with open(args.rms_file) as f:
            cal = json.load(f)
        STATE["rms_up"], STATE["rms_down"] = cal["rms_up_in"], cal["rms_down_in"]
    for i, layer in enumerate(model.model.layers):
        layer.mlp._layer_idx = i
        layer.mlp.forward = types.MethodType(masked_mlp_forward, layer.mlp)
    STATE["tee_dtype"] = torch.float32 if args.tee_precision == "fp32" else torch.float16
    STATE["gpu_dtype"] = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.gpu_dtype]
    torch.backends.cuda.matmul.allow_tf32 = False                       # true fp32 (TF32 has fp16's 10-bit mantissa)
    tag = f"{args.sigma_mode}_{args.tee_precision}" + ("" if args.gpu_dtype == "fp16" else f"_gpu{args.gpu_dtype}")

    data = Dataset(args.dataset_path, args.dataset_type).get_data()
    texts = [str(t) for t in data[args.start:args.start + args.n]]
    batches = [tokenizer(t, return_tensors="pt")["input_ids"][:, :args.max_tokens].to(model.device) for t in texts]

    def run(sigma):
        STATE["sigma"] = sigma
        STATE["gen"] = {}
        STATE["seed"] = args.seed
        outs = []
        with torch.no_grad():
            for ids in batches:
                outs.append(model(input_ids=ids).logits[0].float().cpu())
        return outs

    clean = run(0.0)
    tot_tok = sum(ids.shape[1] - 1 for ids in batches)

    def ppl(logits_list):
        nll = 0.0
        for lg, ids in zip(logits_list, batches):
            nll += F.cross_entropy(lg[:-1], ids[0, 1:].cpu(), reduction="sum").item()
        return math.exp(nll / tot_tok)

    base_ppl = ppl(clean)
    rows = [{"sigma": 0.0, "ppl": base_ppl, "top1_agree": 1.0, "kl": 0.0, "max_dlogit": 0.0}]
    print(f"clean ppl {base_ppl:.4f}", flush=True)
    for s in args.sigmas:
        masked = run(s)
        agree, kl, n, mx = 0, 0.0, 0, 0.0
        for c, m in zip(clean, masked):
            dl = (c - m).abs().max().item()
            mx = max(mx, dl if dl == dl else float("inf"))      # NaN (e.g. fp16 overflow) -> inf
            agree += (c.argmax(-1) == m.argmax(-1)).sum().item()
            kl += F.kl_div(F.log_softmax(m, -1), F.log_softmax(c, -1), log_target=True, reduction="sum").item()
            n += c.shape[0]
        row = {"sigma": s, "ppl": ppl(masked), "top1_agree": agree / n, "kl": kl / n, "max_dlogit": mx}
        rows.append(row)
        print(f"sigma {s:g}: ppl {row['ppl']:.4f}  top1_agree {row['top1_agree']:.4f}  kl {row['kl']:.2e}  max|dlogit| {mx:.3g}", flush=True)

    with open(os.path.join(args.output_dir, f"results_{tag}.json"), "w") as f:
        json.dump({"args": vars(args), "rows": rows}, f, indent=2)
    lines = [f"Utility of masked forward pass (GPU {args.gpu_dtype}, TEE {args.tee_precision}, sigma mode {args.sigma_mode}); "
             f"{len(batches)} Skytrax texts [{args.start}:{args.start + args.n}] x <= {args.max_tokens} tokens", "",
             f"{('ratio' if args.sigma_mode == 'rms' else 'sigma'):>8s} {'ppl':>10s} {'top1_agree':>11s} {'KL':>10s} {'max|dlogit|':>12s}"]
    for r in rows:
        lines.append(f"{r['sigma']:8g} {r['ppl']:10.4f} {r['top1_agree']:11.4f} {r['kl']:10.2e} {r.get('max_dlogit', 0):12.4g}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.output_dir, f"SUMMARY_{tag}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
