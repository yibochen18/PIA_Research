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
