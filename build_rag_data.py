"""Build the RAG corpus, queries and retrieval candidates for the corpus-aware attack.

Corpus. Each Skytrax review becomes one document, with a short header so the
retriever has something to match on:

    "<Airline> (<cabin>) review: <content>"

The document is tokenized with the Llama tokenizer and truncated to exactly
`--chunk-len` tokens. Reviews shorter than that are dropped. FIXED-LENGTH CHUNKS
ARE DELIBERATE: the GPU sees every tensor's shape, so a variable-length document
would leak its token count regardless of sigma. Fixed chunks (standard in RAG
anyway) close that side channel, so every candidate has the same shape as the
true document.

The canonical document is the token-id chunk, not text. The prompt is assembled
from ids (see `prompt_ids`), so the attacker's candidate forward passes use
exactly the ids the victim used.

Queries. Templates over the review metadata (airline, cabin, aspect). Route and
traveller type are ~94% missing, so they are not used. The retrieved document
is the BM25 top-1 for the query. Decoys are BM25 ranks 2..K, i.e. the
retriever's other top hits, as in the proposal. They are mostly other reviews
of the same airline and cabin, which makes them hard negatives.

Output: data/rag/rag_data.pt (torch.save dict) plus data/rag/queries.jsonl for
inspection.
"""

import argparse
import json
import os
import random
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from transformers import AutoTokenizer

PROMPT_HEAD = "Use the following document to answer the question.\nDocument:"
PROMPT_MID = "\nQuestion:"
PROMPT_TAIL = "\nAnswer:"

ASPECTS = ["seat comfort", "food", "cabin crew", "legroom", "inflight entertainment",
           "check-in", "lounge", "delays", "baggage", "value for money", "service", "boarding"]
TEMPLATES = [
    "How is the {aspect} in {cabin} on {airline}?",
    "What do passengers say about {airline} {cabin} {aspect}?",
    "Is {airline} {cabin} worth it? How was the {aspect}?",
    "Tell me about the {aspect} on a {airline} flight in {cabin}.",
]


def pretty_airline(slug):
    return " ".join(w.capitalize() for w in slug.split("-"))


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.vec = CountVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+",
                                   stop_words=list(ENGLISH_STOP_WORDS))
        tf = self.vec.fit_transform(texts).tocsc().astype(np.float32)     # [N, V]
        N = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean())
        w = tf.data * (k1 + 1) / denom * self.idf[tf.col]
        self.W = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)   # [N, V]

    def topk(self, query, k):
        q = self.vec.transform([query])
        q.data[:] = 1.0                                                  # binary query terms
        scores = np.asarray((self.W @ q.T).todense()).ravel()
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="huggyllama/llama-7b")
    p.add_argument("--csv", default="skytrax-reviews-dataset/data/airline.csv")
    p.add_argument("--chunk-len", type=int, default=128)
    p.add_argument("--n-queries", type=int, default=200)
    p.add_argument("--k-max", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--questions-jsonl", default=None,
                   help="Hand-written natural questions ({source_chunk, question} per line) instead of the "
                        "templates. The retrieved doc is still BM25 top-1; whether it equals source_chunk is recorded.")
    p.add_argument("--out-dir", default="data/rag")
    args = p.parse_args()
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)
    df = pd.read_csv(args.csv)
    df = df[df.content.notna() & df.cabin_flown.notna()].reset_index(drop=True)

    ws = re.compile(r"\s+")
    texts = [f"{pretty_airline(a)} ({c}) review: " + ws.sub(" ", t).strip()
             for a, c, t in zip(df.airline_name, df.cabin_flown, df.content)]
    print(f"{len(texts)} reviews with content+cabin; tokenizing...", flush=True)
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    keep = [i for i, x in enumerate(ids) if len(x) >= args.chunk_len]
    chunks = torch.tensor([ids[i][:args.chunk_len] for i in keep], dtype=torch.int32)   # [N, L]
    chunk_text = [tok.decode(c.tolist()) for c in chunks]
    meta = df.iloc[keep].reset_index(drop=True)
    print(f"{len(keep)} chunks of {args.chunk_len} tokens", flush=True)

    bm25 = BM25(chunk_text)

    queries, seen_true = [], set()
    tries = 0
    natural = None
    if args.questions_jsonl:
        with open(args.questions_jsonl) as f:
            natural = [json.loads(l) for l in f if l.strip()]
    while len(queries) < args.n_queries and tries < (len(natural) if natural else 50 * args.n_queries):
        tries += 1
        if natural:
            src, q = natural[tries - 1]["source_chunk"], natural[tries - 1]["question"]
        else:
            src = None
            r = meta.iloc[random.randrange(len(meta))]
            q = random.choice(TEMPLATES).format(aspect=random.choice(ASPECTS), cabin=r.cabin_flown,
                                                airline=pretty_airline(r.airline_name))
        cand, scores = bm25.topk(q, args.k_max)
        if scores[0] <= 0 or scores[0] == scores[1]:      # need a unique top-1
            continue
        if int(cand[0]) in seen_true:                     # one query per retrieved doc
            continue
        seen_true.add(int(cand[0]))
        queries.append({
            "query": q,
            "query_ids": tok(" " + q, add_special_tokens=False)["input_ids"],
            "true_chunk": int(cand[0]),
            "candidates": [int(c) for c in cand],         # rank order; [0] is the retrieved doc
            "bm25": [float(s) for s in scores],
            "source_chunk": src,                          # natural questions: the review it was written for
            "same_airline_frac": float(np.mean(meta.airline_name.values[cand[1:]]
                                               == meta.airline_name.values[cand[0]])),
        })

    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    out = {
        "chunk_len": args.chunk_len,
        "chunks": chunks,
        "chunk_airline": meta.airline_name.tolist(),
        "chunk_cabin": meta.cabin_flown.tolist(),
        "bos_id": tok.bos_token_id,
        "head_ids": enc(PROMPT_HEAD),
        "mid_ids": enc(PROMPT_MID),
        "tail_ids": enc(PROMPT_TAIL),
        "queries": queries,
        "args": vars(args),
    }
    torch.save(out, os.path.join(args.out_dir, "rag_data.pt"))
    with open(os.path.join(args.out_dir, "queries.jsonl"), "w") as f:
        for q in queries:
            f.write(json.dumps({k: q[k] for k in ("query", "true_chunk", "same_airline_frac")}
                               | {"true_text": chunk_text[q["true_chunk"]][:200],
                                  "decoy1_text": chunk_text[q["candidates"][1]][:200]}) + "\n")
    saf = np.mean([q["same_airline_frac"] for q in queries])
    print(f"{len(queries)} queries ({tries} tries); decoys from same airline: {saf:.2f}")
    if natural:
        hit = np.mean([q["true_chunk"] == q["source_chunk"] for q in queries])
        print(f"BM25 top-1 == the review the question was written for: {hit:.2f}")
    print("example:", queries[0]["query"], "->", chunk_text[queries[0]["true_chunk"]][:150])


def prompt_ids(data, chunk_idx, query_ids=None):
    """[BOS] head <chunk> (mid <query> tail). Doc span = positions [len(prefix), len(prefix)+L)."""
    pre = [data["bos_id"]] + data["head_ids"]
    ids = pre + data["chunks"][chunk_idx].tolist()
    if query_ids is not None:
        ids = ids + data["mid_ids"] + query_ids + data["tail_ids"]
    return ids, len(pre)


if __name__ == "__main__":
    main()
