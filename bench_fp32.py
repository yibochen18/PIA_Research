"""Speed cost of running the GPU-side FFN matmuls in fp32 instead of fp16/bf16.

Times Llama-7B up_proj (T x 4096 @ 4096 x 11008) and down_proj (T x 11008 @ 11008 x 4096)
for several token counts T. TF32 is disabled for "fp32" (TF32 has fp16's 10-bit mantissa,
so it would not carry the large masks). TF32 is timed separately for reference only.
Dtypes are interleaved round-robin so contention from other GPU jobs hits them equally.
"""
import argparse, json, os, statistics
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, nargs="+", default=[150, 1024, 4096, 16384])
ap.add_argument("--rounds", type=int, default=7)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--out-dir", default="results/fp32_speed")
args = ap.parse_args()

dev = torch.device("cuda")
SHAPES = {"up_proj": (4096, 11008), "down_proj": (11008, 4096)}
CFG = [("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
       ("fp32", torch.float32, False), ("tf32(ref)", torch.float32, True)]


def time_mm(a, b, tf32):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    for _ in range(3):
        a @ b
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(args.iters):
        a @ b
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / args.iters  # ms


res = {}
lines = [f"GPU: {torch.cuda.get_device_name(0)}  (shared with other jobs; ratios are the robust number)",
         "median ms per matmul over rounds; 'x fp16' = slowdown vs fp16", ""]
for T in args.tokens:
    for name, (k, n) in SHAPES.items():
        tens = {c: (torch.randn(T, k, device=dev, dtype=dt), torch.randn(k, n, device=dev, dtype=dt))
                for c, dt, _ in CFG}
        times = {c: [] for c, _, _ in CFG}
        for _ in range(args.rounds):
            for c, _, tf in CFG:
                times[c].append(time_mm(*tens[c], tf))
        med = {c: statistics.median(v) for c, v in times.items()}
        flops = 2 * T * k * n
        res[f"{name}_T{T}"] = {c: {"ms": med[c], "tflops": flops / med[c] / 1e9,
                                   "x_fp16": med[c] / med["fp16"]} for c in med}
        lines.append(f"{name:9s} T={T:6d}  " + "  ".join(
            f"{c}: {med[c]:7.3f}ms ({flops/med[c]/1e9:5.1f} TF, {med[c]/med['fp16']:4.1f}x)" for c in med))
        del tens
        torch.cuda.empty_cache()

os.makedirs(args.out_dir, exist_ok=True)
json.dump(res, open(f"{args.out_dir}/results.json", "w"), indent=1)
open(f"{args.out_dir}/SUMMARY.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
