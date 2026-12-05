"""Doc-ID accuracy vs number of observed layers (1, 2, 4, 8, 16, 32), contiguous windows (Part 9e).

Offline from saved data (no GPU): every contiguous window of w layers, averaged over window positions.
  shortlist   BM25 top-100 (results/rag_docid/per_query), first 40 queries
  near set    stage-2 simulated set (~800 nearest chunks), full corpus
  full >=     near - union-bound tail (vacuous -> 0 when tail >= 1)
"""
import json, math, os, torch
from analyze_fullcorpus import mc_acc

ratios = [30, 100, 300, 1000, 3000]
scan = torch.load("results/rag_fullcorpus/scan.pt")
A, cands = scan["A"], scan["candidates"]
Q, N = A.shape[:2]
rms = json.load(open("results/rms_llama7b.json"))
rms = torch.tensor([rms["rms_up_in"], rms["rms_down_in"]], dtype=torch.float64)
wa, wb = rms.pow(-2), rms.pow(-1)
Phi = lambda z: 0.5 * torch.erfc(-z / math.sqrt(2))
s2 = [torch.load(f"results/rag_fullcorpus/stage2/per_query/q{q:04d}.pt") for q in range(Q)]
sl = [torch.load(f"results/rag_docid/per_query/q{q:04d}.pt") for q in range(Q)]
masks = []
for q in range(Q):
    m = torch.ones(N, dtype=torch.bool); m[torch.tensor(cands[q])] = False; masks.append(m)
R = len(ratios)
out, lines = {}, [f"Doc-ID vs observed layers (contiguous windows, mean over positions) | {Q} queries | ML, both views", ""]
hdr = f"{'':34s}" + "".join(f"{'r=' + format(x, 'g'):>8s}" for x in ratios)
for w in (1, 2, 4, 8, 16, 32):
    wins = [list(range(s, s + w)) for s in range(0, 33 - w, max(1, w // 2) if w > 1 else 1)]
    sh, nr, fl = torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64)
    for ls in wins:
        s_, n_, t_ = torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64), torch.zeros(R, dtype=torch.float64)
        for q in range(Q):
            s_ += mc_acc(sl[q], ls, wa, wb, ratios, K=100)
            n_ += mc_acc(s2[q], ls, wa, wb, ratios)
            d = (A[q][:, :, ls].double() * wa[:, ls]).sum((1, 2)).sqrt()[masks[q]]
            t_ += torch.stack([Phi(-d / (2 * r)).sum().clamp(max=1.0) for r in ratios])
        s_, n_, t_ = s_ / Q, n_ / Q, t_ / Q
        sh += s_; nr += n_; fl += (n_ - t_).clamp(min=0)
    k = len(wins); sh, nr, fl = sh / k, nr / k, fl / k
    out[w] = {"windows": k, "shortlist_K100": sh.tolist(), "near_set": nr.tolist(), "full_lower_bound": fl.tolist()}
    lines += [f"== {w} layer(s), {k} windows ==", hdr]
    for name, v in (("BM25 shortlist (K=100)", sh), ("all 23,533 chunks, near set (<=)", nr), ("all 23,533 chunks, proven (>=)", fl)):
        lines.append(f"{name:34s}" + "".join(f"{x:8.3f}" for x in v.tolist()))
    lines.append("")
print("\n".join(lines))
json.dump({"ratios": ratios, "by_width": out}, open("results/rag_fullcorpus/fewlayers.json", "w"), indent=2)
open("results/rag_fullcorpus/FEWLAYERS.txt", "w").write("\n".join(lines) + "\n")
