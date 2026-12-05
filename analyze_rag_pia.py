"""Score the original PIA attack (run_rag_pia.sh, Part 9g) separately on the document and question spans."""
import json, os, pickle, torch
data = torch.load("data/rag_natural/rag_data.pt")
L, nm, nt = data["chunk_len"], len(data["mid_ids"]), len(data["tail_ids"])
start = 1 + len(data["head_ids"])
root = "results/rag_pia"
lines = ["Original PIA (invert.py unchanged, layer-24 view, from scratch; naive-r10 = mask std 10 x RMS) on RAG prompts with natural questions",
         f"{'cell':22s}{'n':>4s}{'doc acc':>10s}{'query acc':>11s}"]
res = {}
for cell in sorted(os.listdir(root), key=lambda c: (c != "baseline", float(c.split("-r")[-1]) if "-r" in c else 0)):
    d = os.path.join(root, cell)
    if not os.path.isdir(d):
        continue
    da, qa = [], []
    for f in sorted(x for x in os.listdir(d) if x.endswith(".pkl")):
        i = int(f[:-4])
        _, _, rec = pickle.load(open(os.path.join(d, f), "rb"))
        rec = rec.tolist()
        q = data["queries"][i]
        true = [data["bos_id"]] + data["head_ids"] + data["chunks"][q["true_chunk"]].tolist() + data["mid_ids"] + q["query_ids"]
        qs = start + L + nm
        da.append(sum(rec[j] == true[j] for j in range(start, start + L) if j < len(rec)) / L)
        qa.append(sum(rec[j] == true[j] for j in range(qs, len(true)) if j < len(rec)) / (len(true) - qs))
    if da:
        res[cell] = {"n": len(da), "doc": sum(da) / len(da), "query": sum(qa) / len(qa)}
        lines.append(f"{cell:22s}{len(da):4d}{res[cell]['doc']:10.3f}{res[cell]['query']:11.3f}")
print("\n".join(lines))
json.dump(res, open(os.path.join(root, "results.json"), "w"), indent=2)
open(os.path.join(root, "SUMMARY.txt"), "w").write("\n".join(lines) + "\n")
