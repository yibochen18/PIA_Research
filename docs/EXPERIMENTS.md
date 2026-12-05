# PIA Defense: Research Log

This repo started as the reference code for **Prompt Inversion Attack (PIA)**, Qu et al., IEEE S&P 2025 ([arXiv:2503.09022](https://arxiv.org/abs/2503.09022)); see the top-level `README.md`. On top of that code we are building and evaluating a **defense**. This document records what we tried, what each experiment actually measures, and where things stand. Read it alongside the progress-update deck *"Masking Activations Against Prompt Inversion Attacks"*. The deck is covered in Parts 1–3; Part 4 onward is newer.

---

## 0. Repo map

| File | Purpose |
|---|---|
| `invert.py` | PIA attack (Qu et al.). Stage 1 optimizes soft input embeddings so that the model's activation at layer `--num-invert-layers` matches the observed one. Stage 2 discretizes: embedding-nearest and LM top-k candidates, re-ranked by how well each reproduces the activation. Our additions: `--tee`, `--tee-sigma`, `--tee-seed`, `--adaptive-attacker`, `--whiten-discretization`, `--whitening-eps`, `--blind`. |
| `tee.py` | Software simulation of the mask *as seen by the attacker in the first sweep* (`attacker_view`), and the whitening matrix for the Mahalanobis (adaptive) attacker (`noise_whitening_matrix`). |
| `run_sigma_sweep.sh` | First σ sweep: baseline, plus naive and adaptive attackers at 5 values of σ. Writes `results/sweep/*` and `SUMMARY.txt`. |
| `gpu_view_attack.py` | Second experiment: candidate-discrimination attack on the tensors the GPU actually holds, at every layer (Part 5). |
| `analyze_fewlayers.py` | Part 9e: doc-ID vs number of observed layers (1/2/4/8/16/32), BM25 shortlist and full corpus, offline. |
| `rag_scratch_attack.py` | Part 9g: realistic from-scratch beam attacker (no true tokens), natural questions, corpus and no-corpus settings. |
| `run_rag_pia.sh`, `analyze_rag_pia.py` | Part 9g: original PIA (`invert.py`) on RAG prompts with natural questions, scored per span. |
| `build_rag_data.py` | Part 9: Skytrax → fixed 128-token chunks, user questions (natural via `--questions-jsonl`, or templates), own BM25 retriever, top-100 candidates → `data/rag*/rag_data.pt`. |
| `rag_docid_attack.py` | Part 9: one forward pass per candidate chunk; records ‖D‖² and ⟨D,u⟩ per view, layer and prefix length. |
| `analyze_docid.py` | Part 9: offline sweep over σ (global or per-layer ratio), K, layer slice, view and length. |
| `rag_fullcorpus_scan.py`, `run_fullcorpus_stage2.sh`, `analyze_fullcorpus.py` | Part 9e: doc-ID against the whole corpus (scan, then exact simulation on the nearest chunks, plus a tail bound). |
| `plot_final.py` | Part 9f: **final presentation figures** (realistic attacker, full corpus, fp16/bf16/fp32) → `results/rag_figures/final*.png`. |
| `bench_fp32.py` | Part 9b addendum: fp16 / bf16 / fp32 / TF32 matmul speed for Llama-7B FFN shapes on the local GPU. |
| `utility_check.py` | Third experiment: the full masked forward pass in fp16, giving perplexity, top-1 agreement and KL against the clean model, swept over σ (Part 6). Supports `--sigma-mode rms`. |
| `calibrate_rms.py` | Measures the per-layer RMS of the GPU-visible tensors on held-out prompts [200:250] and writes `results/rms_llama7b.json`. This file is what `--sigma-mode rms` uses (Part 5c). |
| `get_nerr.py` | Extracts named entities from ground-truth prompts (HF `roberta-large-ner-english`) and writes `keywords.json`. |
| `misc.py` | Metrics: token accuracy, BLEU-4, NERR, computed from the per-prompt pickles. |
| `dataset.py`, `utils.py` | Dataset loading (Skytrax CSV and others); weight-mask helpers from the original code. |

Environment: the venv is at `llama/` (`llama/bin/python`), on 2× RTX 4090, using `huggyllama/llama-7b` in fp16. Data: `skytrax-reviews-dataset/data/airline.csv` (clone of `quankiquanki/skytrax-reviews-dataset`).

Long jobs run in detached tmux sessions with a log in `logs/`. For example:
`tmux new-session -d -s NAME 'llama/bin/python ... 2>&1 | tee logs/NAME.log'`.
Pass the local snapshot path as `--base-model-name` and set `HF_HUB_OFFLINE=1`. Otherwise the hub check can hang.

---

## Decision log (chronological)

This log records how the defense and its evaluation evolved. Earlier conclusions are marked as superseded, never deleted.

| Date | What happened | Why / consequence |
|---|---|---|
| 2026-04 | Reproduced PIA on Llama-7B / Skytrax (Part 1). | We needed a trusted attack pipeline and an undefended baseline. |
| 2026-05 (before commit) | Tried a LoRA adapter as the defense; dropped it (Part 2a). | Rank 8 is still ~93–98% recoverable, not utility-exact, the adapter has to be shared with the attacker, and there is no bound. |
| 2026-05 (before commit) | Tried a secret orthogonal rotation; dropped it (Part 2b). | Attack accuracy reaches ~0, but only through obfuscation: the information is preserved and the security rests on keeping R secret. Cleanup is also messy because of the nonlinearities and rectangular W. |
| 2026-05-13 | Adopted the TEE additive Gaussian mask. Ran Experiment 1: σ sweep with naive and Mahalanobis attackers on the layer-24 block output (Part 4). | Cancellation is exact in math, the mask is fresh per crossing, and it fits the TEE-nonlinear / GPU-linear split. Result: PIA collapses at σ ≥ 3. This became the basis of the progress deck. |
| 2026-11-22 | **Threat model clarified** (Part 3). Slide 5 (next participant) is the motivation. We assume a TEE on every participant plus encrypted, attested links between TEEs. The attacker is each machine's own honest-but-curious GPU, which sees Z+r at every FFN matmul, at every layer. | Plain AES between participants is not enough: the receiver must decrypt in order to compute. |
| 2026-11-22 | **Found that Experiment 1 measured the wrong view.** It simulated one layer, output side, with the residual included. The GPU actually sees isotropic Z₁+r₁ and Z₂+r₂ at all 32 layers. | The deck's "attacker observes A+W·r" box and the "info-theoretic floor" claim are not supported. We built `gpu_view_attack.py`. |
| 2026-11-22 | Experiment 2: a candidate-discrimination attack (oracle prefix, ~60 candidates) on the real GPU view (Part 5). | Pooling across layers recovers 99.7% at σ=10. On Experiment 1's own view the candidate test gets 99.8% at σ=3, so **PIA's collapse in Experiment 1 was optimizer failure, not information loss** (supersedes the "σ ≥ 3 → both attackers fail" conclusion). It also corrected our guess that layer 0 is the easiest target: layer 0 is the *best* hidden, because its activations are tiny. |
| 2026-11-22 | Decided the attacker gets the oracle prefix and a candidate list that always contains the true token. | This is deliberately an upper bound on leakage. A defense is convincing only if the upper bound is low. A from-scratch (realistic) attacker gives only a lower bound, so we skip it unless results fall into an ambiguous middle zone. |
| 2026-11-22 | Experiment 3: fp16 utility of the full masked pass (Part 6). | "Bit-exact / zero loss" does not hold in fp16. Cost is ~0 up to σ=3, +0.4% perplexity at σ=10, +4% at σ=30, and the model is broken at σ=100. **No global σ is both usable and secure against the all-layer attacker.** |
| 2026-11-22 | Experiment 2b: participant slices of 2/4/8 layers (Part 5b). | Leakage grows steadily with depth. At σ=10 the first layers are safe and the last layers leak 93–98%. Conclusion: a single global σ is badly allocated. |
| 2026-11-22 | Experiment 4: **per-layer σ = ratio × RMS**, attack and utility (Part 5c). | The goal was to spend noise where it is needed. Result: a **clear improvement on both axes over a global σ**. At ratio 300 (+1.9% perplexity), every 2/4/8-layer participant slice is near chance (≤9%), versus 39–58% for global σ=30 at +4% perplexity. The attacker that pools all 32 layers still recovers 26% (MAP 58% vs a 40% prior). So per-layer σ is the default from now on, and the single-machine / all-layer case remains open. |
| 2026-11-22 | Linked to the final project (RAG corpus-aware attacker; see the proposal). | Today's tools (candidate discrimination pooled over layers, slices, fp16 utility, per-layer σ) carry over directly to the doc-ID attack. Expectation: pooling over a whole document's tokens will break the mask at much larger ratios than single-token recovery does. |
| 2026-11-22 | **Final project, Experiment 9a: corpus-aware doc-ID attack** (Part 9). Fixed 128-token chunks, so that shape does not leak length. | At ratio 300 (+1.9% perplexity), which hides single tokens, the retrieved document is identified 100% of the time (K=100) from any 8-layer slice, and 91–95% from a single layer. Near chance needs ratio ≳3000–10000, far beyond the +28% perplexity of ratio 1000. **The σ needed breaks fp16 (proposal outcome 3).** |
| 2026-11-22 | **Experiment 9e: full-corpus attacker** (all 23,533 chunks, not the BM25 top-100). | Proven lower bound 1.000 (40/40 queries) at ratio 300 for every 8-layer slice. The near set drops only at ratio ≥1000, which fp16 cannot afford anyway. **The shortlist assumption was not inflating 9a.** |
| 2026-11-26 | **Experiment 9g: realistic attacker.** Natural questions; beam search from its own guesses, no oracle prefix; original PIA trimmed to a sanity check. | Done 2026-11-27. At ratio 300 (fp16 limit): with the corpus, 85% of the whole prompt (doc 100%, question 5–11% vs 3% guessing); without the corpus, ~1% (= guessing). fp32 tolerates the noise needed (9b). |
| 2026-11-27 | **fp32 speed on RTX 4090** (9b addendum, `bench_fp32.py`). | GPU matmuls cost 2.6–3.9× vs fp16 (≈3× typical), not the A100/H100 ~16×. fp32 is a practical fix on consumer cards, but a costly one on data-center cards. |
| 2026-12-05 | **Dropped the oracle-prefix token attacker (old 9c/9d) from the project.** | It was handed the true earlier tokens and run on template questions, so it measured an upper bound, not a real attacker. 9g's from-scratch attacker replaces it everywhere; its sections, figures (`plot_rag.py` fig1/fig5) and script (`rag_token_attack.py`) are no longer part of the project. |

---

## 1. Attack reproduction (deck slide 4)

White-box PIA on Llama-7B, Skytrax.

**24 inverted layers, 100 prompts, compared with the paper:**

| Metric | Ours (Llama-7B, 32 layers total) | Paper (Llama-65B, 80 layers total, 60 inverted) |
|---|---|---|
| Token accuracy | 0.7788 | 0.884 |
| BLEU-4 | 0.6576 | 0.843 |
| NERR | 0.6316 | 0.661 |

**Effect of inversion depth (25 prompts):**

| Inverted layers | 8 | 16 | 24 |
|---|---|---|---|
| Token accuracy | 0.9804 | 0.9563 | 0.7515 |
| BLEU-4 | 0.9829 | 0.9425 | 0.6182 |
| NERR | 0.9463 | 0.8030 | 0.5763 |

The more layers are inverted, the lower the accuracy, which matches the paper's Table 2. Absolute numbers are lower than the paper's because our backbone is smaller.

> Erratum: the deck's slide 3 attributes "~88%" to Llama-7B. That number is the paper's **Llama-65B** result.

---

## 2. Design journey: dead ends (deck slides 6–7)

All of these attempts were dropped before anything was committed, and their code has been removed. The full rationale is recorded here so the same questions don't have to be argued again.

### 2a. LoRA rank as a security parameter

Idea: fine-tune an adapter. A grey-box attacker without the adapter weights is then attacking the wrong function, and higher rank means more unknowns for it.

Grey-box PIA against a rank-8 LoRA (Skytrax, 25 prompts):

| | 8 inverted layers | 16 inverted layers |
|---|---|---|
| Token accuracy | 0.9850 | 0.9312 |
| BLEU-4 | 0.9921 | 0.8987 |
| NERR | 0.9452 | 0.8133 |

Dropped for three reasons:
- At rank 8 the prompt is still essentially fully recoverable. This is consistent with the paper's Table 5.
- It isn't utility-exact: the adapter changes the model's outputs.
- In collaborative inference every participant needs the adapter, so the "secret" has to be shared with the attacker.
- Rank gives no provable bound.

No rank sweep was run.

### 2b. Secret orthogonal rotation

Idea: send R·A instead of A, with R kept inside the TEE. PIA run unchanged collapses: token accuracy 0.0034 and BLEU/NERR 0.0, against about 0.98 undefended at 8 layers. Dropped for three reasons:
- It's obfuscation, not encryption. R·A carries exactly the same information as A, so the security rests entirely on R staying secret, and an adaptive attacker could align bases.
- It doesn't commute with the nonlinearities, and undoing it after a matmul requires inverting through W, which is expensive and lossy when W is rectangular.
- A fresh R per prompt needs a secure channel to deliver it, which amounts to building the TEE design anyway.

---

## 3. Current defense: TEE additive mask (deck slide 8)

### Threat model (clarified 2026-11-22)

**Motivation (deck slide 5, Qu et al.'s setting).** In PETALS-style collaborative inference, an honest-but-curious next participant receives the plaintext hidden state and runs PIA on it.

**Assumption.** Every participant runs the TEE design, and hidden states travel only between TEEs over attested, encrypted channels. Encryption on its own is not enough: the receiver has to compute on the hidden state, so it would decrypt it and could then run PIA. It works here because decryption happens inside the receiving TEE.

**Main threat model.** Under that assumption, the only tensors derived from the prompt that ever leave a TEE are the masked FFN matmul inputs and outputs on each machine's own GPU. The attacker is therefore an **honest-but-curious GPU**: it computes correctly but can read its own memory. Our single-machine experiments are the case with one participant. The GPU computes correctly, but it can read anything in its own memory.

### Mechanics, per transformer layer

```
TEE: h ─LN─► Attention ─► +residual ─► h_mid ─LN─► Z₁ ─(+r₁)─►  GPU: gate/up_proj(Z₁+r₁)
TEE: subtract W·r₁ ─► SwiGLU ─► Z₂ ─(+r₂)─►                     GPU: down_proj(Z₂+r₂)
TEE: subtract W_down·r₂ ─► +residual ─► next layer
```

Fresh r ~ N(0, σ²I) is drawn for every crossing from the TEE to the GPU.

> Note: SwiGLU needs both `gate_proj(Z₁)` and `up_proj(Z₁)`. Both are linear and take the same masked input Z₁+r₁. We assume both run on the GPU.

### What the GPU sees

At **every** layer l it sees:
- **Z₁ + r₁**: the post-attention LayerNorm output, 4096-dim, plus isotropic noise of scale σ.
- **Z₂ + r₂**: the SwiGLU output, 11008-dim, plus isotropic noise of scale σ.
- Its own outputs W·(Z + r). These are computed from the inputs above, so they add no new information.

That's 64 noisy views per token, and the views at neighbouring layers are strongly correlated through the residual stream.

> Erratum: the deck's "What the attacker observes: A_true + W·r, Σ = σ²WWᵀ" box describes only the GPU's *outputs*. The inputs carry isotropic noise.

### Claims in the deck and their status

| Claim | Status |
|---|---|
| Utility-exact / "bit-exact cancellation" | **True only in exact arithmetic.** In fp16, (Z+r)·W − r·W ≠ Z·W, and the error grows with σ over the 64 mask/unmask round trips per forward pass. **Not yet measured** (Part 6). A Slalom-style fixed-point / finite-field implementation would make it exact. |
| "Information-theoretic floor at high σ" / "provable" | **Not proven.** What we have is empirical: specific attacks fail. Gaussian masking always leaks *some* information. A true information-theoretic guarantee needs a uniform mask over a finite field (a one-time pad). |
| "Optimal defense-aware attacker" | The Mahalanobis attacker is the right attacker for the single view simulated in Part 4. It is not optimal against the real GPU view, because it doesn't pool across layers. |
| Fresh mask per crossing | Holds by design. It also assumes each activation crosses to the GPU only once: KV cache, no recomputation. |

---

## 4. Experiment 1: σ sweep on the layer-24 block output (deck slides 10–13)

**Script:** `run_sigma_sweep.sh`, which calls `invert.py --tee ...`, then `get_nerr.py` and `misc.py`. **Results:** `results/sweep/SUMMARY.txt`.

**What it simulates** (`tee.py:attacker_view`): the attacker observes the **output of decoder layer 24 (residual stream included) + W_down·r**, at that **single layer**. The **baseline** row is exactly the slide-5 attack: undefended PIA on the hidden state passed between machines. The **masked** rows are a hybrid that neither threat model contains. Under slide 5 nothing is masked, and under Part 3 the GPU never sees the block output. Treat them as a proxy, not a measurement of a real attacker. In particular, they are *not* the GPU's view from Part 3:
- it covers 1 layer out of 32, and the deepest one, which is the hardest for PIA (see Part 1);
- it uses an output-side view, with noise shaped by W_down;
- it doesn't pool across layers.

The results are therefore an **optimistic** (defense-favourable) estimate for the own-GPU threat model.

**Setup:** Llama-7B, 25 Skytrax prompts, 24 inverted layers, σ ∈ {0.1, 0.3, 1, 3, 10}.
- **Naive attacker:** standard PIA, cosine loss.
- **Adaptive attacker:** both stages use the Mahalanobis distance under Σ = σ²·W_down·W_downᵀ, computed via SVD whitening (`--adaptive-attacker --whiten-discretization`). The loss is multiplied by σ² so step sizes are comparable across σ.

| Cell | Token acc | BLEU-4 | NERR |
|---|---|---|---|
| baseline (no defense) | 0.7488 | 0.6104 | 0.4880 |
| naive σ=0.1 | 0.7788 | 0.6579 | 0.6126 |
| adaptive σ=0.1 | 0.7854 | 0.6854 | 0.5015 |
| naive σ=0.3 | 0.5902 | 0.3982 | 0.3998 |
| adaptive σ=0.3 | 0.6981 | 0.5737 | 0.3787 |
| naive σ=1.0 | 0.3716 | 0.1771 | 0.2319 |
| adaptive σ=1.0 | 0.4888 | 0.3103 | 0.1152 |
| naive σ=3.0 | 0.1336 | 0.0231 | 0.0097 |
| adaptive σ=3.0 | 0.1500 | 0.0373 | 0.0555 |
| naive σ=10.0 | 0.0208 | 0.0015 | 0.0288 |
| adaptive σ=10.0 | 0.0145 | 0.0000 | 0.0137 |

**Caveats on these numbers:**
- **Small sample.** n = 25 prompts with a single seed and no error bars. Some cells cross over (σ=0.1 scores above baseline; NERR isn't monotone in σ), which is consistent with noise.
- **Attack failure is not proof of security, and this has now been confirmed.** On this exact view, a direct candidate test recovers 99.8% of tokens at σ=3 and 89% at σ=10. PIA's collapse is an optimization failure (Part 5).
- **NERR bias.** `misc.py:get_nerr` scores a prompt with no named entities as 1.0, which pushes NERR up.
- **Token accuracy floor.** Token accuracy includes the BOS position, which is always correct, so chance level is about 1/length rather than 0. Use `--blind` to get the real floor.

---

## 5. Experiment 2: attacking what the GPU actually holds

**Script:** `gpu_view_attack.py`. **Results:** `results/gpu_view/{results.json,SUMMARY.txt}`.

**Question:** for each σ, can the GPU tell which token is at position j from its masked views?

**Method: candidate discrimination**
1. Take the true prefix (tokens < j). Build a candidate set: the LM's top-32 next tokens, plus the 32 nearest tokens in embedding space, plus the true token.
2. Forward each candidate once and record its clean Z₁ and Z₂ at all 32 layers.
3. For each σ, add a fresh mask to the *true* token's tensors. The attacker picks the candidate with the smallest squared L2 distance. Because the noise is isotropic, this is the maximum-likelihood decision.
4. Score: the fraction of positions where the true token wins. BOS is excluded. Each σ uses 3 mask draws.

**Rows reported:**
- each view at selected layers (0, 1, 8, 16, 24, 31);
- each view pooled over all layers;
- both views pooled (the ML attacker on the GPU's full view), plus a MAP version that adds the LM log-prior;
- LM prior only, which is the σ → ∞ floor for the MAP row;
- the Part 4 view (layer-24 block output + W_down·r, Mahalanobis), for continuity.

**Why this attacker is deliberately strong:** it gets the oracle prefix and a small candidate set that is guaranteed to contain the answer. So:
- if it *fails* at some σ, that is meaningful evidence for the defense;
- if it *succeeds*, the result gives a lower bound on the σ the defense needs.

The LM-prior-only row shows how much the oracle prefix alone gives away.

**Run:**
```bash
tmux new-session -d -s gpuview \
  'llama/bin/python gpu_view_attack.py --dataset-len 25 --max-tokens 64 2>&1 | tee logs/gpuview.log'
```

**Results (2026-11-22).** 25 prompts, ≤64 tokens each, 1543 positions, 3 mask draws, about 60 candidates per position. Chance is about 0.017. The LM prior alone gets 0.402. Values are token accuracy.

| View | σ=0.3 | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|
| up_in L0 | 1.000 | 0.564 | 0.065 | 0.017 | 0.011 | 0.008 |
| up_in L16 | 1.000 | 0.999 | 0.771 | 0.084 | 0.019 | 0.011 |
| up_in L31 | 1.000 | 0.998 | 0.824 | 0.177 | 0.031 | 0.015 |
| down_in L0 | 0.440 | 0.048 | 0.012 | 0.009 | 0.006 | 0.005 |
| down_in L31 | 1.000 | 1.000 | 0.997 | 0.868 | 0.305 | 0.048 |
| up_in, all layers pooled | 1.000 | 1.000 | 1.000 | 0.972 | 0.365 | 0.040 |
| down_in, all layers pooled | 1.000 | 1.000 | 1.000 | 0.984 | 0.581 | 0.086 |
| **both views, all layers (ML)** | 1.000 | 1.000 | 1.000 | **0.997** | **0.757** | **0.111** |
| **both views, all layers (MAP)** | 1.000 | 1.000 | 1.000 | 0.999 | 0.920 | 0.497 |
| Exp. 1 view (block_out L24 + W_down·r) | 1.000 | 1.000 | **0.998** | 0.892 | 0.245 | 0.039 |

Per-coordinate RMS of the clean tensors:

| Layer | up_in RMS | down_in RMS |
|---|---|---|
| L0 | 0.05 | 0.008 |
| L16 | 0.26 | 0.13 |
| L31 | 0.37 | 0.93 |

Full table: `results/gpu_view/SUMMARY.txt`.

**Findings:**
1. **Layer 0 is the *best*-hidden layer at a fixed σ, not the worst.** Its activations are tiny, so a given σ swamps them. Deeper layers have larger activations and leak more. (This reverses an earlier guess.)
2. **Pooling across layers is what breaks the defense.** No single view survives σ=10 except down_in at L31. Pooling all 64 views still recovers 99.7% of tokens at σ=10, 76% at σ=30, and 11% at σ=100 (chance is 1.7%). With the LM prior added (MAP), it recovers 50% at σ=100, against 40% from the prior alone.
3. **PIA failing in Experiment 1 was an optimization failure, not information loss.** On the very same Exp. 1 view, PIA got 0.15 at σ=3 and 0.01 at σ=10. A direct candidate test gets 0.998 and 0.892.

*Caveat:* this attacker is given the true prefix and a small candidate set. A realistic attacker would do worse. In a multi-participant (Petals) deployment, each GPU hosts only a slice of the layers and can pool only those. All-32-layer pooling is therefore the worst case, and pooling over a slice is the realistic setting.

---

### 5b. Participant slices (the realistic Petals setting)

`results/gpu_view_slices/SUMMARY.txt`. The attacker is the same as in Part 5, but it pools both views only over one block of contiguous layers, i.e. the layers a single participant would host. The main rows reproduce Part 5 exactly (same seed).

Token accuracy, ML attacker, oracle prefix:

| Slice | σ=3 | σ=10 | σ=30 | σ=100 |
|---|---|---|---|---|
| 2 layers, L0–1 (best hidden) | 0.196 | 0.019 | 0.010 | 0.007 |
| 2 layers, L30–31 (worst) | 0.999 | 0.926 | 0.393 | 0.052 |
| 2 layers, mean of 16 slices | 0.880 | 0.367 | 0.073 | 0.018 |
| 4 layers, L0–3 | 0.707 | 0.061 | 0.016 | 0.007 |
| 4 layers, L28–31 (worst) | 1.000 | 0.954 | 0.475 | 0.070 |
| 4 layers, mean of 8 slices | 0.955 | 0.537 | 0.129 | 0.025 |
| 8 layers, L0–7 | 0.987 | 0.301 | 0.037 | 0.014 |
| 8 layers, L24–31 (worst) | 1.000 | 0.976 | 0.579 | 0.082 |
| 8 layers, mean of 4 slices | 0.996 | 0.719 | 0.236 | 0.037 |
| All 32 layers (Part 5) | 1.000 | 0.997 | 0.757 | 0.111 |

**Findings:**
- **Leakage grows steadily with depth.** Every slice leaks more than the one before it, because activation RMS grows with depth (Part 5). At σ=10, the participant hosting L0–1 is at chance level, while the one hosting L30–31 still gives away 93% of tokens.
- **At the σ values that cost almost nothing (≤3), every slice of 4 or more layers leaks ≥70%.**
- **At σ=10 (+0.4% perplexity), the early-layer participants are protected, but the last-layer participants are not** (worst slice is 0.93–0.98 for every width). At σ=30 (+4% perplexity), the worst slice still leaks 39–58%.
- **Implication:** a single global σ is badly allocated. It over-protects the early layers and under-protects the late ones. The next experiment is σ scaled per layer (to the tensor's RMS, i.e. a fixed SNR), measuring both utility and attack.

### 5c. Per-layer σ scaled to activation size (Experiment 4, running)

**Motivation (from 5b).** Attack success depends on noise relative to signal, not on σ itself, and activation RMS grows about 10–100× from L0 to L31. With a global σ, the early layers get far more noise than they need (which also wastes fp16 precision), while the deep layers get too little.

**Method.**
1. `calibrate_rms.py` measures the per-layer RMS of up_in and down_in on held-out prompts [200:250].
2. Noise std at layer l and view v is set to ratio × RMS_{l,v}. The swept ratios are 1, 3, 10, 30, 100, 300, 1000.
3. Attack: `gpu_view_attack.py --sigma-mode rms`. With unequal σ, the ML attacker weights each view by 1/σ_l² (the Gaussian log-likelihood). The code now does this in both modes; in global mode it is equivalent to before.
4. Utility: `utility_check.py --sigma-mode rms`.

**Output:** `results/rms_llama7b.json`, `results/gpu_view_perlayer/`, `results/utility/SUMMARY_rms_fp32.txt`. Logs: `logs/perlayer-*.log`.

**Results (2026-11-22).** Same 25 prompts / 1543 positions as Part 5. Chance is 0.017; the LM prior alone gets 0.402. The RMS values in calibration match Part 5's (L0 up/down 0.049/0.007, L31 0.366/0.967). Files: `results/gpu_view_perlayer/SUMMARY.txt`, `results/utility/SUMMARY_rms_fp32.txt`.

| ratio (noise / RMS) | Perplexity (clean 13.589) | Top-1 unchanged | KL | All 32 layers, ML | All, MAP | Worst 2-layer slice | Worst 4-layer | Worst 8-layer | Mean 8-layer |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 13.587 | 0.994 | 3.0e-5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 30 | 13.596 | 0.990 | 2.0e-4 | 1.000 | 1.000 | 0.976 | 0.998 | 1.000 | 0.986 |
| 100 | 13.614 (+0.2%) | 0.971 | 2.2e-3 | 0.969 | 0.989 | 0.238 | 0.437 | 0.686 | 0.512 |
| **300** | **13.853 (+1.9%)** | **0.925** | 2.2e-2 | **0.256** | 0.583 | **0.041** | **0.050** | **0.093** | 0.069 |
| 1000 | 17.390 (+28%) | 0.744 | 0.26 | 0.035 | 0.417 | 0.019 | 0.023 | 0.020 | 0.018 |

**Compared with a global σ at matched utility cost:**

| Setting | Perplexity | Top-1 unchanged | All 32 layers ML | Worst 2-layer slice | Worst 8-layer slice |
|---|---|---|---|---|---|
| Global σ=10 | +0.45% | 0.968 | 0.997 | 0.926 | 0.976 |
| Per-layer ratio 100 | +0.18% | 0.971 | 0.969 | **0.238** | **0.686** |
| Global σ=30 | +4.1% | 0.878 | 0.757 | 0.393 | 0.579 |
| Per-layer ratio 300 | +1.9% | 0.925 | 0.256 | **0.041** | **0.093** |

**Findings:**
1. **Per-layer σ wins on both axes.** At about the same or lower utility cost, the worst participant slice drops from 93% to 24% (ratio 100 vs σ=10), and from 39–58% to 4–9% (ratio 300 vs σ=30).
2. **The noise needed is huge relative to the signal.** It takes a noise std about 100–300× each tensor's RMS before single tokens are hidden. The reason is that the attacker sums evidence over 4096 or 11008 coordinates and several layers. Even so, fp16 tolerates it surprisingly well: +1.9% perplexity at 300×.
3. **Realistic Petals participant (≤8 layers): ratio 300 brings every slice close to chance**, at a cost of +1.9% perplexity and 7.5% of top-1 next tokens flipped. That is the first configuration in this project that is both nearly secure (under the strong oracle-prefix attacker) and arguably usable.
4. **Single-machine / all 32 layers: still leaks at ratio 300.** ML recovers 26% (chance 1.7%), and MAP recovers 58% against a 40% prior. It takes ratio 1000 (+28% perplexity) to close the gap.
5. The Experiment 1 proxy view (row "old:" in the summary) also needs ratio ≥300 to fall below 10%.
6. *Caveat for the RAG project:* these numbers are per token. Identifying a document pools evidence over all of its tokens, so it will need much larger ratios.

## 6. Experiment 3: utility cost in fp16

**Script:** `utility_check.py`. **Results:** `results/utility/SUMMARY_global_fp32.txt`.

The full masked forward pass is run with both FFN crossings at all 32 layers. GPU matmuls are in fp16. The TEE computes W·r and the subtraction in fp32. It is compared against the clean fp16 model on 50 held-out Skytrax texts (indices 100–150, ≤256 tokens each).

| σ | Perplexity | Top-1 next token unchanged | KL(clean‖masked) |
|---|---|---|---|
| 0 (clean) | 13.589 | 1.000 | 0 |
| 0.01 – 1 | 13.588 – 13.590 | ≈0.996 | ≤4e-5 |
| 3 | 13.594 | 0.988 | 2.8e-4 |
| 10 | 13.650 (+0.4%) | 0.968 | 3.3e-3 |
| 30 | 14.141 (+4%) | 0.878 | 5.7e-2 |
| 100 | 777 (broken) | 0.145 | 4.0 |

The ~0.4% disagreement at tiny σ comes from the fp32 TEE path differing slightly from the pure-fp16 clean path. It is not caused by the mask.

**Conclusion:** cancellation is *not* free in fp16. The cost is negligible up to σ≈3, small at σ=10, noticeable at σ=30, and the model is destroyed at σ=100.

## 7. Where this leaves the Gaussian mask

| σ | Utility | Attacker pooling all layers (ML) |
|---|---|---|
| ≤3 | Essentially free | Recovers ~100% |
| 10 | +0.4% perplexity | Recovers 99.7% |
| 30 | +4% perplexity, 12% of top-1 tokens flip | Recovers 76% (MAP: 92%) |
| 100 | Model broken | Recovers 11% (MAP: 50%, against a 40% prior) |

**Against the worst-case attacker, no σ is both usable and secure.** Even against a single view, it takes σ≈10–30 before the leakiest layers (the deep down_proj inputs) stop leaking.

**Updated with per-layer σ (Part 5c).** Allocating noise in proportion to each layer's RMS is strictly better. For a realistic Petals participant hosting ≤8 layers, ratio 300 brings token recovery near chance (≤9%) at +1.9% perplexity. The all-32-layer (single-machine) attacker still recovers 26–58% at that setting. Closing that gap costs +28% perplexity at ratio 1000. In short, the Gaussian mask is borderline viable per participant and not viable against an attacker that sees every layer.

## 8. Next steps

1. **Update the deck.**
   - Fix the attacker-view box.
   - Relabel Experiment 1 as a proxy.
   - Replace "bit-exact / zero loss" with the Part 6 numbers.
   - Replace "information-theoretic floor" with the Part 7 table.
   - Fix the 88% attribution.
2. ~~Slice sweep~~: done (Part 5b). Early slices are safe at σ=10; late slices are not.
3. ~~Per-layer σ~~: done (Part 5c). It is now the default allocation. Possible follow-ups: optimize the per-layer allocation beyond plain proportionality; add bf16 to the utility check (fewer mantissa bits, so likely more costly).
4. **Slalom-style masking.** Use fixed-point arithmetic and a uniform mask over a finite field. This gives exact cancellation and makes each view information-theoretically hidden, which fixes both the utility and the pooling problem.
5. Systems cost: real TEE timing, and the overhead of transfers between the CPU/TEE and the GPU.

---

## 9. Final project: corpus-aware attacker on RAG prompts (branch `rag-final-project`)

*Short overview, status and headline numbers: [RAG_FINAL_PROJECT.md](RAG_FINAL_PROJECT.md). This part is the detailed log.*

Proposal: *"Can Noise Masking Stop Prompt Recovery When the Attacker Knows the RAG Corpus?"* (Yibo Chen, Michael Zhou, Kevin Mo). In RAG, the retrieved document makes up most of the prompt. An attacker who knows the corpus does not have to invert those tokens. It only has to decide *which* of K candidate documents was retrieved, a statistical test whose evidence accumulates across tokens, dimensions, the two views and every layer. The question: **is the σ that stops this test below the σ at which fp16/bf16 masking stops being lossless?**

### Threat model for this project

There are two views of the same model, and both hold at once. In Petals-style collaborative inference, **each participant's GPU is a separate honest-but-curious adversary**. Every participant has a TEE, and hidden states travel between participants only TEE-to-TEE over attested, encrypted channels. The additive mask protects the handoff from each TEE to **its own GPU**, not the link between participants. Each GPU therefore sees the masked up_in/down_in (Part 3) **for the layers it hosts**. A single-machine run that pools all 32 layers is the worst case: one participant hosting the whole model. Observing a slice of 8 layers is the realistic Petals case. Hence the layer-slice tables below.

### Design decisions

- **Corpus: Skytrax reviews.** One review is one document, with a header `"<Airline> (<cabin>) review: <content>"`.
- **Fixed-length chunks (128 Llama tokens).** Each document is truncated to exactly `--chunk-len` tokens, and shorter reviews are dropped (23,533 of 38,520 remain). *Why:* the GPU sees every tensor's shape. A variable-length document would reveal its token count whatever σ is, and that count alone would rule out most candidates. Fixed chunks, which are standard in RAG anyway, close this side channel, so every candidate has the same shape as the true document. The canonical document is the token-id chunk, and prompts are assembled from ids, so the victim and the attacker use identical ids.
- **Prompt:** `[BOS] "Use the following document to answer the question.\nDocument:" <chunk> "\nQuestion:" <query> "\nAnswer:"`. The document precedes the query, so under causal attention its activations do not depend on the query.
- **Queries:** the doc-ID runs (9a, 9e) used 200 template queries over airline × cabin × aspect, one per retrieved document; doc-ID does not depend on the query, because the document precedes it. The question attacks (9g) use 220 natural, LLM-written questions instead.
- **Retriever:** BM25 (own implementation, `build_rag_data.py`). The retrieved document is the top-1 hit. **Decoys are ranks 2..K**, the retriever's other top hits, and 67% of them are reviews of the same airline, so they are hard negatives.
- **Victim vs attacker activations:** the victim's tensors come from the full prompt (with the query). The attacker's candidate tensors come from its own forward passes without the query. The true candidate's distance is therefore a small numeric residual, not exactly 0, as it would be in practice.

### 9a. Document identification (`rag_docid_attack.py`, `analyze_docid.py`)

The ML decision under isotropic Gaussian noise is min_c Σ‖Z_c − O‖², summed over the selected views, layers and chunk positions. With O = Z_t + σu and D_c = Z_c − Z_t, this equals ‖D_c‖² − 2σ⟨D_c, u⟩ + (a term common to every candidate). So **one forward pass per candidate** records a = ‖D_c‖² and b_t = ⟨D_c, u_t⟩ for T = 16 noise draws, per view, layer and chunk-prefix length. Every (σ, K, layer set, view, length) cell is then computed offline. The noise u is fresh per query, per crossing and per position, and shared across candidates, as it is for a real attacker.

Reported: doc-ID accuracy (chance = 1/K), and token accuracy over the retrieved span (positional match between the guessed chunk and the true chunk; a random decoy gives the floor). These are broken down by K ∈ {2, 10, 100}, by layers observed (all, 8-layer slices, single layers), by view, and by chunk tokens observed.

```bash
llama/bin/python build_rag_data.py                       # -> data/rag/rag_data.pt
tmux new-session -d -s ragdocid 'HF_HUB_OFFLINE=1 llama/bin/python rag_docid_attack.py 2>&1 | tee logs/ragdocid.log'
llama/bin/python analyze_docid.py                        # -> results/rag_docid/SUMMARY.txt
```

#### 9a results (2026-11-22, 200 queries, K up to 100 BM25 decoys, 128-token chunks, 16 mask draws per query)

`results/rag_docid/SUMMARY_rms.txt` (per-layer σ = ratio × RMS, the current default) and `SUMMARY_global.txt`. Sanity check: the true candidate's own pooled ‖D‖² (victim's activations vs the attacker's recomputation) is about 10, against about 5.4 million for the nearest decoy. So the attacker's recomputation matches what the victim's GPU saw to within numerical noise.

**Doc-ID accuracy, K = 100 (chance 0.01), per-layer σ:**

| ratio (noise / RMS) | fp16 utility (Part 5c) | All 32 layers | Any 8-layer slice (L0–7 … L24–31) | Single layer (L0 / L16 / L31) |
|---|---|---|---|---|
| 100 | +0.2% perplexity | 1.000 | 1.000 | 1.000 |
| **300** | **+1.9% perplexity** (setting that protects tokens) | **1.000** | **1.000** | 0.91–0.95 |
| 1000 | +28% perplexity | 1.000 | 0.83–0.87 | 0.12–0.13 |
| 3000 | fp16 overflows (NaN) | 0.47 | 0.11 | 0.02 |
| 10000 | | 0.04 | 0.02–0.03 | 0.01 |

With a global σ: at σ = 30 (+4% perplexity), every 8-layer slice is at 1.000. At σ = 100 the model is already broken (Part 6), and the slices are at 0.53–1.00.

**K and length (per-layer σ, all layers):** K = 2 is still at 0.96 at ratio 3000. In the first 8 tokens a document can't be told apart from same-airline decoys, because they share the header. At ratio 300, 16 tokens are enough (0.93), and 32 tokens give 1.000.

**Findings:**
1. **At the setting that hides single tokens, document identification is fully successful.** At ratio 300 a realistic attacker without the corpus recovers ~1% of tokens, the same as guessing (9g). On the same slices, the retrieved document is identified 100% of the time out of 100 hard decoys. So the whole retrieved span (128 tokens) is recovered.
2. **The σ needed is ~10–30× the per-token requirement.** Every participant slice needs ratio ≳3000 to fall near chance, and the all-layer attacker needs ≳10000. Ratio 1000 already costs +28% perplexity in fp16, and bf16 is broken at 300 (9b). **This is outcome row 3 of the proposal: the σ that stops corpus-aided recovery breaks both fp16 and bf16.**
3. It matches the √(observed values) scaling argument in the proposal. A single layer and 16 tokens already identify the document at ratio 300, so splitting the model across more participants does not rescue the defense.
4. **bf16 makes it worse** (9b): it is broken at ratio 300, so in bf16 there is no ratio that is usable *and* hides even a single token from an 8-layer slice.
5. Implication: Gaussian masking cannot protect RAG content against an attacker who knows the corpus. This needs an exact mask (Slalom-style finite-field, Part 8, step 4) or another tool.

### 9b. Utility side: fp16 vs bf16

This is `utility_check.py` (Part 6) with a new `--gpu-dtype {fp16,bf16}` option: the GPU's masked matmuls run in that dtype, the TEE stays in fp32, and the clean reference stays the fp16 model. A max |Δlogit| column was added; NaN output is reported as inf. Setup: per-layer σ, 50 held-out Skytrax texts. Files: `results/utility/SUMMARY_rms_fp32.txt` (fp16) and `SUMMARY_rms_fp32_gpubf16.txt` (bf16).

| ratio | fp16 perplexity (clean 13.589) | fp16 top-1 unchanged | bf16 perplexity | bf16 top-1 unchanged |
|---|---|---|---|---|
| 10 | 13.587 | 0.994 | 13.618 (+0.2%) | 0.973 |
| 30 | 13.596 | 0.990 | 13.820 (+1.7%) | 0.926 |
| 100 | 13.614 (+0.2%) | 0.971 | 16.61 (+22%) | 0.774 |
| 300 | 13.853 (+1.9%) | 0.925 | 19,822 (broken) | 0.004 |
| 1000 | 17.39 (+28%) | 0.744 | broken | 0 |
| 3000 | NaN (fp16 overflow) | 0 | broken | 0 |

bf16 has 8 mantissa bits against fp16's 11, so it tolerates about 10× less noise: it is broken at ratio 300, the ratio fp16 handles at +1.9%. fp16, in turn, overflows its range (max 65504) at ratio 3000.

**GPU in fp32** (`utility_check.py --gpu-dtype fp32`, TF32 disabled; log `logs/utilfp32.log`). Clean ppl 13.589.

| ratio | 300 | 1000 | 3000 | 10000 | 30000 | 100000 |
|---|---|---|---|---|---|---|
| ppl | 13.588 | 13.590 | 13.589 | 13.592 (+0.02%) | 13.593 (+0.03%) | 13.657 (+0.5%) |
| top-1 agree | 0.995 | 0.996 | 0.995 | 0.992 | 0.981 | 0.954 |

In fp32 the mask costs essentially nothing up to ratio 10000, where doc-ID is near chance (all layers: 0.006 of the full corpus near set; 8 layers ≈0.003). **The defense is a precision problem, not a fundamental one.** Rounding error scales as ratio × machine epsilon: fp16/TF32 have a 10-bit mantissa (ε≈5e-4), bf16 has 7 bits (ε≈4e-3), and fp32 has 23 bits (ε≈6e-8). Feasibility cost: on an A100, fp32 (non-tensor-core) matmul is ~16× slower than fp16 tensor cores (19.5 vs 312 TFLOPS), and on an H100 it is similar; it also doubles weight memory. TF32 does not help, because it has fp16's mantissa. Even ratio 100000, 10× past what any attacker setting needs, costs only +0.5% perplexity.

**Measured speed on our RTX 4090 (2026-11-27, `bench_fp32.py` → `results/fp32_speed/`).** This supersedes the "~16×" estimate above, which is the A100/H100 datasheet ratio. We timed Llama-7B up_proj/down_proj matmuls at T = 150 / 1024 / 4096 / 16384 tokens, with TF32 off, interleaving dtypes; the GPU was shared with other jobs, so the ratios are the robust number:

| T tokens | fp16 | bf16 | fp32 | TF32 (reference only, can't carry the mask) |
|---|---|---|---|---|
| 150 (one RAG prompt) | 1.0× (56 TFLOPS) | 1.0× | **3.7–3.9×** (14.6 TFLOPS) | 2.0× |
| 1024 | 1.0× (79) | 1.0× | **2.6×** (30) | 2.0× |
| 4096 | 1.0× (83) | 0.95× | **2.8–3.0×** (29) | 1.9× |
| 16384 | 1.0× (85) | 0.95× | **2.7–2.9×** (30) | 1.9× |

**fp32 costs ~3× on the GPU matmuls of a consumer card, not 16×**, because the 4090's fp32 non-tensor-core rate (~82 TFLOPS peak) is high relative to its fp16 tensor rate. Not measured: end-to-end latency, which also includes TEE work and transfers, so the real slowdown is ≤3×; and single-token decode, which is memory-bound, so fp32's 2× bytes should cost ~2×. Memory: fp32 weights for 8 layers are ~6.5 GB, which fits on a 24 GB card; the full 7B model (~26 GB) does not fit on one 4090. Data-center GPUs keep the ~16× gap, so whether fp32 is practical depends on the hardware.

### 9e. Full-corpus attacker (`rag_fullcorpus_scan.py`, `run_fullcorpus_stage2.sh`, `analyze_fullcorpus.py`)

**Why.** 9a hands the attacker a shortlist: the BM25 top-100 for the user's query, which is guaranteed to contain the true chunk. A real attacker never sees the query, so it cannot build that list. It must score the true chunk against **all 23,533 chunks**. More decoys means more chances for one to beat the true chunk by luck.

**Method.** There are two stages, plus a bound for what is not simulated.
1. **Stage 1 (scan).** For 40 queries, one pass over the corpus records the noise-free distance ‖Z_c − Z_t‖² from every chunk to every victim, per view and layer. A chunk's activations do not depend on the query, so one forward pass per chunk serves all 40 victims.
2. **Stage 2.** The exact Monte Carlo of 9a runs on each query's nearest 200 chunks for every layer set, unioned with its BM25 top-100.
3. **The rest.** A union bound covers everything else: P(some unsimulated chunk wins) ≤ Σ Φ(−‖D_c‖_w / 2r), where ‖·‖_w weights each layer by 1/RMS². The reported full-corpus accuracy is a **lower bound**: near-set accuracy minus that tail bound.

The analysis also reports whether the BM25 shortlist already contained the hardest decoys (the nearest decoy in the corpus vs the nearest in the top 100).

**Results** (40 queries × all 23,533 chunks, ML, both views, full chunk; `results/rag_fullcorpus/SUMMARY.txt`). The noise-free true chunk is the nearest of all 23,533 in 40/40 queries for every layer set. The nearest decoy in the whole corpus is only ~1% closer than the nearest in the BM25 top-100 (distance ratio 0.987–0.994), so BM25 had already surfaced roughly the hardest decoys.

| layers | metric | r=100 | r=300 | r=1000 | r=3000 |
|---|---|---|---|---|---|
| all 32 | BM25 shortlist K=100 | 1.000 | 1.000 | 1.000 | 0.467 |
| all 32 | **full corpus (≥, proven)** | **1.000** | **1.000** | **0.998** | — |
| all 32 | near set (~800 nearest, simulated) | 1.000 | 1.000 | 1.000 | 0.239 |
| 8-layer slices (range) | BM25 shortlist K=100 | 1.000 | 1.000 | 0.83–0.87 | 0.10–0.12 |
| 8-layer slices | **full corpus (≥, proven)** | **1.000** | **1.000** | — | — |
| 8-layer slices | near set (simulated) | 1.000 | 1.000 | 0.66–0.69 | 0.02–0.03 |
| single layer (L0/L16/L31) | near set (simulated) | 1.000 | 0.73–0.88 | 0.02–0.04 | ~0 |

"—" means the union bound is vacuous there (the tail sums past 1), so only the near-set number is available. That is an *upper* estimate of full-corpus accuracy, since adding chunks can only add competitors.

**Takeaway:** scoring against the whole corpus instead of a handed-over shortlist changes nothing at the operating point. At ratio 300, the most noise fp16 tolerates (+1.9% perplexity), any 8-layer participant identifies the retrieved review among all 23,533 with provable 100% accuracy on these 40 queries. The corpus does make the attack harder at high noise (ratio 1000, 8 layers: 0.87 → ~0.67), but those ratios already cost +28% perplexity in fp16 and break bf16. The 9a conclusion stands. The attacker also does not need the retriever or the query: its own pass over the corpus is enough.

**How few layers are enough?** (`analyze_fewlayers.py`, offline from saved data, so no GPU run; every contiguous window of w layers, averaged over window positions; `results/rag_fullcorpus/FEWLAYERS.txt`). Accuracy against all 23,533 chunks at ratio 300, the fp16 operating point:

| layers seen | near set (upper estimate) | proven lower bound |
|---|---|---|
| 1 | 0.844 | — (vacuous) |
| 2 | 0.996 | 0.843 |
| 4 | 1.000 | 1.000 |
| 8 | 1.000 | 1.000 |

At ratio 1000 (+28% perplexity, fp16), the near set is 0.04 / 0.10 / 0.27 / 0.67 / 0.97 for 1 / 2 / 4 / 8 / 16 layers. **Splitting the model finer does not save fp16.** A participant holding only 4 layers is still provably 100% at ratio 300, and even a single layer identifies the document ~84% of the time out of 23,533. Hiding the document from a 1-layer participant needs ratio ~1000, which fp16 cannot afford and which breaks bf16.

### 9g. Realistic attacker: natural questions, built from scratch (`rag_scratch_attack.py`, `run_rag_pia.sh`)

**Why (decision 2026-11-26).** A realistic attacker never sees any true token and faces natural questions, not templates, so 9g rebuilds the question (and, without the corpus, the document) from its own guesses only.

**Questions.** 220 natural questions (`data/rag/natural_questions.jsonl`), written by Claude, one per randomly sampled review (seed 7). Styles are varied: lowercase/typos, abbreviations, long and short, comparisons, complaints. They paraphrase and do not copy review text. The retrieved doc is still BM25 top-1. It equals the review the question was written for in 67% of cases; the rest retrieve a similar review, which is also realistic. Built with `build_rag_data.py --questions-jsonl ... --out-dir data/rag_natural`: 219 queries (one duplicate retrieval dropped), 50% same-airline decoys.

**Attacker** (`rag_scratch_attack.py`). Beam search (beam 4), never given a true token. Candidates per step:
- the LM top-32 given the beam's *own* prefix;
- if layer 0 is observed, the 16 tokens whose post-LN0 embedding is nearest to the masked up_in[0].

Both use only public weights and the GPU's view. Candidate score = beam score + LM log-prob (MAP only) − ½·Σ_layers ||act − O||²/σ_l², with one fixed mask draw per prompt and per-layer σ = ratio × RMS. Modes:
- **MAP:** LM + observation;
- **ML:** observation only;
- **LM only:** no observation, the language-guessing baseline. **The leakage is attack − LM only.**

Public information it gets: the template text and the lengths. Two settings:
- `corpus`: the document is already identified (9a/9e) and it decodes the question;
- `scratch`: it decodes the document and then the question.

**Original PIA on the same prompts** (`run_rag_pia.sh`, `analyze_rag_pia.py`): `invert.py`, unchanged original algorithm, on 10 natural-question prompts with the layer-24 view as in Part 4. **Trimmed to a sanity check (decision 2026-11-26):** undefended baseline + naive at ratio 10. Part 4 already showed PIA collapses at low σ, and 9g's beam attacker is the real test, so a full sweep (~5 GPU-hours) would add little. The sanity check confirms (a) PIA works on RAG prompts undefended and (b) the published attack already fails at low noise. tee-sigma = ratio × RMS(down_in, L24) = ratio × 0.2233. Ratios 1–300, plus the undefended baseline.

**Results** (2026-11-27). Token accuracy on the span; `results/rag_scratch/SUMMARY_{corpus,scratch}.txt`, `results/rag_pia/SUMMARY.txt`.

*Corpus setting: document known, decode the question.* 100 natural questions, mean 24 tokens. LM only: 0.033. Ceiling (true token in LM top-32 given the true prefix): 0.862.

| ratio | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|
| MAP all 32 | 0.943 | 0.750 | 0.522 | 0.112 | 0.034 |
| MAP L0-7 | 0.942 | 0.580 | 0.244 | 0.050 | 0.029 |
| ML all 32 | 0.943 | 0.757 | 0.511 | 0.034 | 0.005 |
| ML L0-7 | 0.944 | 0.620 | 0.160 | 0.007 | 0.000 |

*Scratch setting: no corpus, decode the document and then the question.* 30 prompts. LM only: doc 0.009, question 0.005.

| ratio | 30 | 100 | 300 |
|---|---|---|---|
| doc, MAP all 32 / L0-7 | 0.621 / 0.439 | 0.110 / 0.035 | 0.009 / 0.007 |
| question, MAP all 32 / L0-7 | 0.597 / 0.369 | 0.104 / 0.036 | 0.005 / 0.005 |

*Whole prompt* (doc + question tokens, weighted 128 : ~24, MAP). With corpus, doc accuracy = doc-ID = 1.0 at ratio ≤ 300 (9e).

| ratio | 30 | 100 | 300 |
|---|---|---|---|
| with corpus, all 32 / L0-7 | 0.960 / 0.933 | 0.924 / 0.880 | **0.859 / 0.849** |
| no corpus, all 32 / L0-7 | 0.617 / 0.428 | 0.109 / 0.035 | **0.008 / 0.007** |

*Original PIA* (`invert.py` unchanged, layer-24 view, 10 prompts):

| cell | doc | question |
|---|---|---|
| no defense | 0.835 | 0.778 |
| ratio 10 | 0.213 | 0.103 |

**Takeaways.**
1. **Against an attacker without the corpus, ratio 300 hides the prompt completely** (realistic attacker = LM-only guessing).
2. **With the corpus, ratio 300 still yields 85% of the whole prompt.** The document is identified exactly (9e). The question stays mostly hidden: 5% (8 layers) and 11% (all 32), against 3% from guessing. It leaks at ratio 100: 24% / 52%. Knowing the document helps rebuild the question (52% vs 10% from scratch at r=100, all layers).
3. **The original PIA is a weak test of this defense.** At ratio 10 it gets 10% of the question where the beam attacker gets 94%. This matches Part 4: its collapse is an optimization failure, not security.
4. **Answer to the proposal: outcome 3.** The noise that makes the corpus attack fail (ratio ≳3000–10000) breaks fp16 and bf16. In fp32 it is affordable for accuracy (9b), at a speed cost.


### Limitations of the RAG setup

- **One retrieved chunk per prompt** (the proposal's setup). Real RAG often concatenates the top 3–5 chunks. With several chunks, each chunk's activations depend on the chunks before it. The attacker would then identify them in order (chunk 1 first, then chunk 2 given chunk 1, …). We expect this to be equally easy, but it is not measured.
- **LLM-written questions.** Skytrax has no real user questions, so the 9g questions are written by Claude: natural, but not real user logs.
- **BM25 retriever.** Real systems often use dense (embedding) retrievers. The retriever only determines which decoys are on the shortlist; 9e removes the shortlist entirely.
- **No vector database.** Production RAG stores chunks in a vector DB (FAISS, Chroma, pgvector, …). That is just storage plus search. It decides *which* chunk is retrieved but never touches the attacked GPU. The GPU only ever sees the prompt with the chunk pasted in, whatever store the chunk came from. The attack needs a copy of the *documents*, not the database software or its index. Swapping BM25 for a vector DB would change which review is retrieved for a query, but not what the attacker observes or how it scores. (Out of scope: if the retriever's embedding model also runs on an untrusted GPU, the query embedding is a separate leak surface.)
- **No answer generation.** Every activation the attacker uses is produced while the prompt is processed (prefill). Generating an answer would only add more views of the same prompt.

### 9f. Figures (`plot_final.py` → `results/rag_figures/`, copies in `docs/figures/`)

**Final figures (2026-11-28, `plot_final.py`). Use these for the presentation:**

- `final0_prior.png` (added 2026-12-01): background slide on ordinary prompts, no corpus. The prior-work sweep (Part 4: original PIA and the Mahalanobis PIA, 25 prompts, layer-24 view; absolute σ converted to noise ratio as σ / RMS(down_in, L24) = σ / 0.2233, so σ = 10 ≈ ratio 45) next to the 9g from-scratch attacker's whole-prompt accuracy (8 layers and all 32). The two curves use different prompts and views, so read them as "PIA gives up early; a stronger attacker needs ratio ~300", not as a matched comparison.
- `final1_headline.png`: what leaks vs noise, in two panels: an 8-layer GPU (L0–7) and a whole-model GPU. Lines:
  - which review (full-corpus near-set estimate, 9e);
  - the user's question with the corpus known (9g MAP);
  - the whole prompt without the corpus (9g scratch, doc + question weighted by token count).

  Also marked: the bf16 and fp16 limits (last ratio with ≤ +2% perplexity), a shaded "needs fp32" region, and the 3% guessing baseline.
- `final2_utility.png`: perplexity vs ratio for GPU math in fp16, bf16 and fp32. fp16's overflow at ratio 3000 is marked, and the band shows the noise needed to hide the document (3000–10000).
- `final3_layers.png`: exact-review accuracy (of 23,533) vs the number of layers hosted, at ratios 300 / 1000 / 3000 (from `fewlayers.json`).
- `final4_attackers.png`: question recovery, original PIA vs our attacker, with no noise and at ratio 10. **Dropped from the deck (2026-12-01):** it is not like-for-like. The 94% bar has the document already identified and sees 8 layers × 2 views; PIA sees one layer and no corpus. `final0_prior.png` makes the same point on no-corpus prompts.
- `final5_fp32_speed.png`: measured fp32 slowdown on the RTX 4090 vs the A100/H100 datasheet ~16×.

### Not done yet

- Repeated retrieval of the same document across queries, which gives the attacker more fresh-noise looks.
- Several retrieved chunks per prompt (top 3–5).
- Exact integer masking (Slalom-style).
