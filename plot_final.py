"""Final-presentation figures (Part 9, realistic attacker). Writes results/rag_figures/final_*.png.

  final0_prior.png         prior-work PIA vs our attacker on ordinary prompts (no corpus)
  final1_headline.png      what leaks vs noise, 8-layer GPU and whole-model GPU, with format limits
  final2_utility.png       model quality vs noise in fp16 / bf16 / fp32
  final3_layers.png        which-document accuracy vs number of layers the GPU hosts (full corpus)
  final4_attackers.png     original PIA vs our attacker on the user's question
  final5_fp32_speed.png    fp32 matmul slowdown vs fp16 on RTX 4090

Inputs: results/rag_fullcorpus/{results,fewlayers}.json, results/rag_scratch/results_{corpus,scratch}.json,
results/rag_pia/results.json, results/utility/results_rms_fp32*.json, results/fp32_speed/results.json,
data/rag_natural/rag_data.pt (mean question length).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # reference palette, fixed order
INK, INK2, GRID, SURFACE, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f1f0ec"
OUT = "results/rag_figures"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})


def load(p):
    with open(p) as f:
        return json.load(f)


def style(ax, xlabel, ylabel, title=None, logx=True):
    ax.set_facecolor(SURFACE)
    if logx:
        ax.set_xscale("log")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    if title:
        ax.set_title(title, color=INK, loc="left")


def line(ax, x, y, color, marker, label, ls="-"):
    ax.plot(x, y, color=color, lw=2, ls=ls, marker=marker, ms=7, mec=SURFACE, mew=1.5, label=label)


def pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    fc = load("results/rag_fullcorpus/results.json")
    few = load("results/rag_fullcorpus/fewlayers.json")
    cor = load("results/rag_scratch/results_corpus.json")
    scr = load("results/rag_scratch/results_scratch.json")
    pia = load("results/rag_pia/results.json")
    util = {"fp16": load("results/utility/results_rms_fp32.json"),
            "bf16": load("results/utility/results_rms_fp32_gpubf16.json"),
            "fp32": load("results/utility/results_rms_fp32_gpufp32.json")}
    data = torch.load("data/rag_natural/rag_data.pt")
    L = data["chunk_len"]
    qlen = sum(len(q["query_ids"]) for q in data["queries"][:scr["n_prompts"]]) / scr["n_prompts"]

    # ---- Fig 1: headline -------------------------------------------------------------------
    qa = cor["spans"]["query"]["acc"]
    sq, sd = scr["spans"]["query"]["acc"], scr["spans"]["doc"]["acc"]
    q_r = cor["args"]["ratios"]
    s_r = scr["args"]["ratios"]
    guess = qa["LM only"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    for ax, sl, title in ((axes[0], "L0-7", "GPU hosts 8 of 32 layers (layers 0–7)"),
                          (axes[1], "all", "GPU hosts the whole model (32 layers)")):
        ax.axvspan(300, 1e5, color=BAND, zorder=0)
        ax.text(3500, 0.55, "beyond fp16\n(needs fp32)", color=INK2, fontsize=8)
        for x, name in ((30, "bf16 limit"), (300, "fp16 limit")):
            ax.axvline(x, color=INK2, lw=1.1, ls="--")
            ax.text(x * 0.88, 0.97, name, rotation=90, color=INK2, fontsize=8, va="top", ha="right")
        line(ax, fc["ratios"], fc["sets"][sl]["near_set"], BLUE, "o",
             "Which review was retrieved (attacker knows corpus)")
        line(ax, q_r, [qa[f"MAP r={r:g} {sl}"] for r in q_r], ORANGE, "s",
             "User's question (attacker knows corpus)")
        line(ax, s_r, [(L * sd[f"MAP r={r:g} {sl}"] + qlen * sq[f"MAP r={r:g} {sl}"]) / (L + qlen) for r in s_r],
             AQUA, "^", "Whole prompt (attacker does not know corpus)")
        ax.axhline(guess, color=INK2, lw=1, ls=":")
        ax.text(9, guess + 0.025, f"guessing the question ({guess:.0%})", color=INK2, fontsize=8)
        style(ax, "noise ratio (noise std ÷ typical activation size)", "fraction recovered" if sl == "L0-7" else "",
              title)
        ax.set_xlim(8, 1.5e4)
        ax.set_ylim(0, 1.02)
        pct(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.suptitle("Noise hides the user's question, but not which document was retrieved", x=0.01, ha="left",
                 color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/final1_headline.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)

    # ---- Fig 2: utility ---------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
    base = util["fp16"]["rows"][0]["ppl"]
    for name, c, m in (("fp16", BLUE, "o"), ("bf16", ORANGE, "s"), ("fp32", AQUA, "^")):
        rows = [r for r in util[name]["rows"] if r["sigma"] > 0]
        ok = [r for r in rows if r["ppl"] == r["ppl"]]
        line(ax, [r["sigma"] for r in ok], [r["ppl"] for r in ok], c, m, f"GPU math in {name}")
        for r in rows:
            if r["ppl"] != r["ppl"]:                                   # NaN: overflow
                ax.plot(r["sigma"], 3e5, marker="X", ms=10, color=c, mec=SURFACE)
                ax.text(r["sigma"] * 1.15, 3e5, f"{name} overflows", color=INK2, fontsize=8, va="center")
    ax.axhline(base, color=INK2, lw=1, ls=":")
    ax.text(1.1, base * 1.25, f"clean model ({base:.2f})", color=INK2, fontsize=8)
    ax.axvspan(3000, 10000, color=BAND, zorder=0)
    ax.text(3300, 3e3, "noise needed\nto hide the\ndocument", color=INK2, fontsize=8)
    style(ax, "noise ratio (noise std ÷ typical activation size)", "perplexity (log scale, lower is better)",
          "Only fp32 keeps the model working at the noise needed")
    ax.set_yscale("log")
    ax.set_ylim(10, 1e6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "final2_utility.png")

    # ---- Fig 3: layers ---------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
    widths = sorted(int(w) for w in few["by_width"])
    for r, c, m in ((300, BLUE, "o"), (1000, ORANGE, "s"), (3000, AQUA, "^")):
        i = few["ratios"].index(r)
        line(ax, widths, [few["by_width"][str(w)]["near_set"][i] for w in widths], c, m, f"noise ratio {r}")
    style(ax, "layers hosted by the attacker's GPU", "picks the exact review (of 23,533)",
          "Even a GPU holding 2–4 layers identifies the document at ratio 300")
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths, [str(w) for w in widths])
    ax.set_ylim(0, 1.02)
    pct(ax)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    save(fig, "final3_layers.png")

    # ---- Fig 0: prior work, defense vs attackers on ordinary prompts (no corpus) -------------
    # Prior-work sweep (Part 4, results/sweep/, 25 Skytrax prompts, layer-24 view): absolute σ on
    # down_in at L24, converted to the per-layer noise ratio via RMS(down_in, L24).
    rms24 = load("results/rms_llama7b.json")["rms_down_in"][24]
    sig = [0.1, 0.3, 1.0, 3.0, 10.0]
    prior = {"naive": [0.7788, 0.5902, 0.3716, 0.1336, 0.0208],
             "adaptive": [0.7854, 0.6981, 0.4888, 0.1500, 0.0145]}
    pr = [s / rms24 for s in sig]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
    whole = lambda sl, r: (L * sd[f"MAP r={r:g} {sl}"] + qlen * sq[f"MAP r={r:g} {sl}"]) / (L + qlen)
    line(ax, pr, prior["naive"], INK2, "o", "Original PIA (prior work)")
    line(ax, pr, prior["adaptive"], INK2, "D", "PIA with noise-aware loss (prior work)", ls="--")
    line(ax, s_r, [whole("all", r) for r in s_r], AQUA, "^", "Our attacker, GPU hosts all 32 layers")
    line(ax, s_r, [whole("L0-7", r) for r in s_r], AQUA, "v", "Our attacker, GPU hosts 8 layers", ls="--")
    g0 = (L * sd["LM only"] + qlen * sq["LM only"]) / (L + qlen)
    ax.axhline(g0, color=INK2, lw=1, ls=":")
    ax.text(0.5, g0 + 0.02, "guessing", color=INK2, fontsize=8)
    style(ax, "noise ratio (noise size ÷ activation size)", "prompt tokens recovered",
          "Ordinary prompts, attacker without a corpus")
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0.5, 1, 3, 10, 30, 100, 300], ["0.5", "1", "3", "10", "30", "100", "300"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    pct(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "final0_prior.png")

    # ---- Fig 4: attackers ------------------------------------------------------------------
    pq = {c: pia[c]["query"] for c in ("baseline", "naive-r10")}
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    groups = ["no noise", "noise ratio 10"]
    vals = {"Original PIA (unchanged)": [pq["baseline"], pq["naive-r10"]],
            "Our attacker (knows the defense)": [None, qa["MAP r=10 L0-7"]]}
    w = 0.36
    for k, (name, vs) in enumerate(vals.items()):
        for g, v in enumerate(vs):
            if v is None:
                continue
            x = g + (k - 0.5) * w
            ax.bar(x, v, w - 0.04, color=(BLUE, ORANGE)[k], label=name if g == 1 or k == 0 and g == 0 else None)
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(groups)), groups)
    style(ax, "", "user's question recovered", "The original PIA badly underestimates leakage", logx=False)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.15)
    pct(ax)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(dict(zip(lab, h)).values(), dict(zip(lab, h)).keys(), frameon=False, fontsize=8, loc="upper left")
    ax.text(-0.38, -0.16, "Original PIA: 10 prompts, layer-24 view. Ours: 100 prompts, layers 0–7. "
            "Our attacker was not run without noise.", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5)
    save(fig, "final4_attackers.png")

    # ---- Fig 5: fp32 speed -----------------------------------------------------------------
    sp = load("results/fp32_speed/results.json")
    Ts = sorted({int(k.split("_T")[1]) for k in sp})
    fig, ax = plt.subplots(figsize=(7.5, 4.0), facecolor=SURFACE)
    xs = range(len(Ts))
    f32 = [(sp[f"up_proj_T{T}"]["fp32"]["x_fp16"] + sp[f"down_proj_T{T}"]["fp32"]["x_fp16"]) / 2 for T in Ts]
    ax.bar(xs, f32, 0.55, color=BLUE, label="fp32 on RTX 4090 (measured)")
    for x, v in zip(xs, f32):
        ax.text(x, v + 0.3, f"{v:.1f}×", ha="center", color=INK, fontsize=9)
    ax.axhline(16, color=INK2, lw=1.1, ls="--")
    ax.text(len(Ts) - 0.6, 16.4, "A100 / H100: ~16× (datasheet, not measured)", color=INK2, fontsize=8, ha="right")
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.text(len(Ts) - 0.6, 1.3, "fp16 = 1×", color=INK2, fontsize=8, ha="right")
    ax.set_xticks(list(xs), [f"{T:,}" for T in Ts])
    style(ax, "tokens per matrix multiply (150 = one RAG prompt)", "slowdown vs fp16",
          "fp32 GPU math costs ~3× on our RTX 4090 (measured)", logx=False)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 18)
    save(fig, "final5_fp32_speed.png")
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("final")))


if __name__ == "__main__":
    main()
