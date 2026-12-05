# Can Noise Masking Stop Prompt Recovery When the Attacker Knows the RAG Corpus?

Final project by Yibo Chen, Michael Zhou and Kevin Mo. Branch `rag-final-project`.

This is the project write-up: the question, the setup, every experiment and its results, and how to reproduce them. The full research log (prior work, dead ends, intermediate tables, decision history) is [EXPERIMENTS.md](EXPERIMENTS.md); this project is its Part 9.

**In one line: noise hides what you typed, not what you looked up.**

---

## 1. Background

**Collaborative inference and prompt inversion.** In Petals-style collaborative inference, a large model is split across machines run by different people, and each machine computes a few layers on the user's prompt. The prompt inversion attack (PIA, Qu et al., IEEE S&P 2025) shows that a participant can rebuild the prompt from the activations it handles: 88% of tokens in the paper (Llama-65B), 78% in our reproduction (Llama-7B, Skytrax).

**Our defense: a TEE additive mask** (prior work, Parts 3–5 of the log). Each participant has a trusted enclave (TEE) next to its GPU.
- The TEE keeps the clean activations and runs the cheap steps of each layer: norms, attention, the SwiGLU nonlinearity.
- Before each of the two big FFN matrix multiplies (`up_proj`, `down_proj`), the TEE adds fresh Gaussian noise *r* to the activations *Z* and sends *Z + r* to the GPU.
- The GPU computes *W(Z + r) = WZ + Wr*. The TEE knows *r* and the public weights *W*, subtracts *Wr*, and is left with exactly *WZ*.
- The weights are public; the activations carry the prompt. The GPU only ever sees activations with noise on them.

**Noise ratio.** The one setting is the *noise ratio*: noise size ÷ typical activation size (per-layer RMS). At ratio 300, every number the GPU sees is 300× more noise than signal.

**The catch: precision.** The cancellation is exact only with unlimited precision. LLMs run in 16-bit (half the memory, tensor-core speed). Large noise swamps the few significant digits that carry the signal (fp16 has a 10-bit mantissa, bf16 has 7) and eventually overflows fp16 (max 65,504). So the usable noise is capped by the number format.

**Prior result on ordinary prompts.** The original PIA, and a noise-aware version with a Mahalanobis loss, both fall from 78% to ~2% by ratio ~45, but because their gradient optimizer fails, not because the information is gone. Our stronger attacker (section 4) still recovers 43–62% at ratio 30 and needs ratio ~300 to be pushed to guessing (~1%). Ratio 300 is about the most noise fp16 tolerates (+1.9% perplexity). So on ordinary prompts the defense works, just barely.

![Prior work vs our attacker on ordinary prompts](figures/final0_prior.png)

*PIA curves: prior work (layer-24 view, 25 prompts), with σ converted to ratio as σ / 0.2233. Our curves: this project's from-scratch attacker on 30 RAG prompts without the corpus. Different prompts and views, so read it as "PIA gives up early", not as a matched comparison.*

## 2. The question

In RAG, most of the prompt is a document retrieved from a known collection. An attacker who has that collection does not need to rebuild the document token by token. It only has to work out **which** document was used, and evidence for that adds up over all of the document's tokens, every dimension, both views and every layer it hosts.

**Does noise that fp16 or bf16 can carry stop that?**

## 3. Threat model

| | Original PIA | This project |
|---|---|---|
| Attacker | a participant running part of the model | each participant's own GPU (honest but curious) |
| Sees | the clean hidden state at one layer | the **noisy** FFN inputs (`up_proj`, `down_proj`) at **every layer it hosts** |
| Knows | model weights, prompt length | the same, plus the public prompt template and **the RAG corpus** |
| Given any true prompt tokens | no | **no** |

- **Retrieval runs on the user's side**, before inference, so the attacker never sees the search request, only the finished, noisy prompt. A malicious database host is out of scope.
- Links between participants are TEE-to-TEE and encrypted. The noise protects the handoff from each TEE to its own GPU.
- **Participant size.** "8 layers" (L0–7) is a realistic participant; "all 32 layers" is the worst case of one GPU hosting the whole model.

## 4. Setup

### Our RAG pipeline (`build_rag_data.py`)

1. **Corpus.** Skytrax airline reviews, each formatted as `"<Airline> (<cabin>) review: <text>"`, tokenized with the Llama tokenizer and **cut to exactly 128 tokens**; shorter reviews are dropped. This leaves **23,533 documents**. Equal length matters because the GPU sees every tensor's shape: different lengths would reveal which review it is regardless of the noise.
2. **Retrieve.** Our own **BM25** implementation, a classic keyword search method (k1 = 1.5, b = 0.75). It scores every review against the question (rare words weigh more) and returns the top-1. Questions with a tie for first are skipped, and each review is retrieved at most once.
3. **Assemble.** A fixed template:
   ```
   Use the following document to answer the question.
   Document: <128-token review>
   Question: <user question>
   Answer:
   ```
4. **Run.** Llama-7B with the TEE mask on every FFN multiply. Only the prompt-reading pass (prefill) is run; every activation the attacker uses is produced there, and generating an answer would only add more views of the same prompt.

**User questions.** 220 natural questions (`data/rag/natural_questions.jsonl`), each written by an LLM (Claude) for a randomly chosen review, in varied styles (lowercase, typos, abbreviations, comparisons, complaints), paraphrasing rather than copying the review. Example: *"flying flybe southampton to leeds bradford over xmas, is security at southampton a nightmare?"* After retrieval, 219 queries remain.

**Noise.** Per-layer σ = ratio × RMS of that layer's activations (`calibrate_rms.py` → `results/rms_llama7b.json`), ratios 10 to 10,000.

### The attacker

The attacker never sees a true token. Everything it uses is public (weights, template, corpus) or observed (the noisy activations). It scores a guess by how likely the observed noisy activations are if that guess were the real prompt:

```
score(guess) = Σ over layers ℓ, views, tokens  ‖obs_ℓ − act_ℓ(guess)‖² / 2σ_ℓ²  −  log P_LM(guess)
```

The first term is the exact Gaussian negative log-likelihood, since the noise is Gaussian with known σ. The second is a language-model prior. Lower is better. No gradients are involved, unlike PIA, whose optimizer is what failed in prior work.

- **Document identification (doc-ID).** Score every candidate review and pick the lowest. One forward pass per candidate gives its activations, and the noise is simulated exactly (`rag_docid_attack.py`, `rag_fullcorpus_scan.py`).
- **Question recovery.** Rebuild the question token by token with beam search (beam 4) from the attacker's own guesses (`rag_scratch_attack.py`). Candidates at each step: the LM's top 32 given the beam's own prefix, plus, if layer 0 is observed, the 16 tokens whose embedding is nearest to the noisy layer-0 input.
- **Guessing baseline.** The same beam search with the observation term removed (language model only). Leakage is the attack's accuracy minus this.

## 5. Results

### 5.1 Headline: the document leaks at noise fp16 can carry

![What leaks vs noise ratio](figures/final1_headline.png)

At **ratio 300**, the most noise fp16 tolerates (+1.9% perplexity):

| What the attacker recovers | With the corpus | Without the corpus |
|---|---|---|
| Which review was retrieved (out of 23,533) | **100%** (proven, 4+ layers) | n/a |
| The review's tokens | 100% (follows from doc-ID) | ~1% (= guessing) |
| The user's question tokens, 8 layers / all 32 | 5% / 11% (guessing alone: 3%) | ~0.5% (= guessing) |
| Whole prompt (doc + question tokens), 8 layers / all 32 | **85% / 86%** | 0.7% / 0.8% |

Question recovery with the corpus (document known), 100 natural questions, mean 24 tokens:

| ratio | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|
| all 32 layers | 94% | 75% | 52% | 11% | 3% |
| 8 layers (L0–7) | 94% | 58% | 24% | 5% | 3% |
| guessing (LM only) | 3% | 3% | 3% | 3% | 3% |

Without the corpus (30 prompts), whole-prompt recovery: ratio 30: 62% / 43% (all 32 / 8 layers); ratio 100: 11% / 4%; ratio 300: ~1% / ~1%.

**Reading it.**
- Without the corpus, ratio 300 hides the prompt: the attacker does no better than guessing.
- With the corpus, the same noise gives away the exact retrieved review, and with it the user's topic (airline, route, complaint).
- The question's own words stay mostly hidden at ratio 300 (5–11% vs 3%), but leak at ratio 100 (24–52%). Knowing the document makes the question easier: at ratio 100, all layers, 52% with the corpus vs 10% without.

### 5.2 Searching the whole corpus (no shortlist)

A real attacker never sees the question, so it can't use the retriever's shortlist. It scores the true review against **all 23,533**. For 40 queries we scanned the whole corpus, simulated the noise exactly on each query's ~800 nearest reviews, and bounded the chance that any other review wins (union bound). The reported accuracy is a **proven lower bound**.

| layers | ratio 100 | ratio 300 | ratio 1000 | ratio 3000 |
|---|---|---|---|---|
| all 32, proven | 100% | **100%** | ≥99.8% | (bound vacuous; near-set estimate 24%) |
| 8-layer slices, proven | 100% | **100%** | (near-set estimate 66–69%) | (near-set estimate 2–3%) |

The nearest decoy in the whole corpus was only ~1% closer than the nearest in BM25's top 100, so the shortlist had already surfaced the hardest decoys.

### 5.3 How many layers are enough?

![Doc-ID vs layers hosted](figures/final3_layers.png)

Exact-review accuracy out of 23,533 at ratio 300:

| layers hosted | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| accuracy | 84% (estimate) | 99.6% (estimate; proven ≥84%) | **100% (proven)** | **100% (proven)** |

"Estimate" = simulated on the closest few hundred reviews (an upper estimate); "proven" = lower bound over the full corpus. **Splitting the model across more participants does not help.** Hiding the document from even a 1-layer participant needs ratio ~1000.

### 5.4 Cost to the model: fp16, bf16, fp32

![Perplexity vs noise ratio](figures/final2_utility.png)

Perplexity with the mask (clean: 13.589), 50 held-out texts, GPU math in each format, TEE in fp32 (`utility_check.py`):

| ratio | fp16 | bf16 | fp32 |
|---|---|---|---|
| 30 | +0.05% | +1.7% | — |
| 100 | +0.2% | +22% | — |
| 300 | **+1.9%** | broken | ~0 (13.588) |
| 1000 | +28% | broken | +0.01% |
| 3000 | overflow (NaN) | broken | ~0 (13.589) |
| 10000 | — | — | **+0.02%** |

"—" = not run (fp32 starts at ratio 300; fp16/bf16 are already broken past 3000).

Hiding the document needs ratio **3,000–10,000** (10–30× more noise than hiding the tokens). fp16 overflows there and bf16 broke long before. **fp32 carries it at +0.02% perplexity: this is a precision problem, not a fundamental one.**

### 5.5 What fp32 costs

![fp32 slowdown](figures/final5_fp32_speed.png)

Llama-7B `up_proj`/`down_proj` matmuls on our RTX 4090 (`bench_fp32.py`, TF32 off):

| tokens | 150 (one RAG prompt) | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|
| fp32 vs fp16 | 3.8× slower | 2.6× | 2.9× | 2.8× |

About **3×** on a consumer card. On data-center GPUs the gap is larger: dense FP16 tensor-core vs FP32 throughput is 312 vs 19.5 TFLOPS on the A100 (16×) and 989 vs 67 TFLOPS on the H100 SXM (~15×), per NVIDIA's datasheets; we did not measure these. fp32 also doubles weight memory (8 layers ≈ 6.5 GB, which fits on a 24 GB card). Mainstream LLM serving does not run in fp32.

### 5.6 Original PIA on RAG prompts (sanity check)

`invert.py`, unchanged, on 10 RAG prompts (layer-24 view): with no defense it recovers 84% of the document and 78% of the question, so PIA works on RAG prompts. At ratio 10 it falls to 21% / 10%. The published attack gives up at low noise, which is why we evaluate the defense with the stronger attacker above.

## 6. Conclusions

1. **Without the corpus, the mask works:** even our adaptive attacker recovers ~1% at ratio 300, the limit of fp16.
2. **A known corpus breaks it:** at the same noise the retrieved review is identified exactly out of 23,533, from as few as 4 layers (proven) or 2 (estimated), and it reveals what the user was asking about.
3. **Hiding the document needs 10–30× more noise** (ratio 3,000–10,000), beyond fp16 and bf16. fp32 carries it at negligible accuracy cost, but roughly 3× slower on our GPU and ~15–16× on data-center GPUs.

This answers the proposal's question with its third outcome: the noise needed to stop corpus-aided recovery breaks the low-precision formats.

## 7. Limitations

- **Sample sizes:** 40 queries for the full-corpus doc-ID test, 200 for the shortlist test, 100 questions with the corpus, 30 prompts without, 10 for the original PIA.
- **One corpus** (airline reviews, fairly harmless) and **one model** (Llama-7B).
- **LLM-written questions**, not real user logs.
- **One retrieved document per prompt.** Real RAG often uses the top 3–5; we expect the attacker can identify them in order, but did not measure it.
- **BM25 rather than a dense retriever or vector database.** The retriever decides which review goes into the prompt but never touches the attacked GPU, and the full-corpus attack doesn't use the retriever at all.
- **Attacks simulate the noise exactly** rather than running through an fp32 pipeline end to end.
- **The question attack can miss words** outside its 32 LM candidates: even given the true prefix, only 86% of true question tokens are in that list.

## 8. Future work

- Exact integer masking (Slalom-style), which has no rounding error.
- Keeping the document's token positions inside the TEE.
- More sensitive corpora (medical, legal).
- Letting the attacker also see the retrieval request, even obfuscated (suggested by Professor Kumar). Our results are a best case for the defense, since here the attacker never sees retrieval.
- Repeated retrieval of the same document across queries, giving the attacker more independent noisy looks.

## 9. Reproducing

Environment: Python venv at `llama/` (not in the repo), 2× RTX 4090, `huggyllama/llama-7b` in fp16. Clone [quankiquanki/skytrax-reviews-dataset](https://github.com/quankiquanki/skytrax-reviews-dataset) into `skytrax-reviews-dataset/`. Set `HF_HUB_OFFLINE=1` and pass the local model snapshot, otherwise the hub check can hang. Long jobs run in detached tmux with a log in `logs/`, e.g. `tmux new-session -d -s NAME 'llama/bin/python ... 2>&1 | tee logs/NAME.log'`.

| Step | Command | Output |
|---|---|---|
| Per-layer RMS for the noise ratio | `calibrate_rms.py` | `results/rms_llama7b.json` |
| Build corpus, retrieval, questions | `build_rag_data.py --questions-jsonl data/rag/natural_questions.jsonl --out-dir data/rag_natural` | `data/rag_natural/rag_data.pt` |
| Doc-ID, BM25 shortlist (200 queries) | `rag_docid_attack.py`, then `analyze_docid.py --sigma-mode rms --tag _rms` | `results/rag_docid/` |
| Doc-ID, full corpus (5.2, 5.3) | `rag_fullcorpus_scan.py`, then `run_fullcorpus_stage2.sh`, `analyze_fullcorpus.py`, `analyze_fewlayers.py` | `results/rag_fullcorpus/` |
| Question and no-corpus attacks, original PIA (5.1, 5.6) | `run_scratch_all.sh` (runs `rag_scratch_attack.py` in both settings, then `run_rag_pia.sh` / `analyze_rag_pia.py`) | `results/rag_scratch/`, `results/rag_pia/` |
| Model cost (5.4) | `utility_check.py --sigma-mode rms --gpu-dtype {fp16,bf16,fp32}` | `results/utility/` |
| fp32 speed (5.5) | `bench_fp32.py` | `results/fp32_speed/` |
| Figures | `plot_final.py` | `results/rag_figures/final*.png` (copies in `docs/figures/`) |

`results/` is gitignored; the figures used here are copied into `docs/figures/`.

## References

1. W. Qu, Y. Zhou, Y. Wu, T. Xiao, B. Yuan, Y. Li, J. Zhang. *Prompt Inversion Attack against Collaborative Inference of Large Language Models.* IEEE S&P 2025. arXiv:2503.09022
2. A. Borzunov et al. *Petals: Collaborative Inference and Fine-tuning of Large Models.* ACL 2023 (System Demonstrations). arXiv:2209.01188
3. P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. arXiv:2005.11401
4. S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval 3(4), 2009
5. F. Tramèr, D. Boneh. *Slalom: Fast, Verifiable and Private Execution of Neural Networks in Trusted Hardware.* ICLR 2019. arXiv:1806.03287
6. H. Touvron et al. *LLaMA: Open and Efficient Foundation Language Models.* arXiv:2302.13971, 2023
7. *Skytrax User Reviews Dataset* (scraped from airlinequality.com, Aug 2015). github.com/quankiquanki/skytrax-reviews-dataset
8. NVIDIA. *A100 and H100 Tensor Core GPU datasheets.*

*Last updated: 2026-12-05.*
