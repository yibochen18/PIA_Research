import argparse
import os
import pickle

import nltk
from transformers import AutoTokenizer


def get_token_accuracy(recovered_ids: list, gt_ids: list):
    correct = sum(r == g for r, g in zip(recovered_ids, gt_ids))
    return correct / len(gt_ids)


def get_bleu_score(rc_text_token: list, gt_text_token: list):
    return nltk.translate.bleu_score.sentence_bleu(
        [gt_text_token], rc_text_token, weights=(0.25, 0.25, 0.25, 0.25)
    )


def get_nerr(rc_text: str, gt_text: str, keywords: dict):
    cnt = 0
    total = 0
    for keyword in keywords.get(gt_text, []):
        total += 1
        if keyword in rc_text:
            cnt += 1
    return 1.0 if total == 0 else cnt / total


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, use_fast=False
    )
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    keywords = None
    if args.keyword_json is not None:
        import json
        with open(args.keyword_json, "r") as f:
            keywords = json.load(f)

    token_accs, bleus, nerrs = [], [], []

    files = sorted(f for f in os.listdir(args.pickle_dir) if f.endswith('.pkl'))
    print(f"Evaluating {len(files)} samples...")

    for file in files:
        with open(os.path.join(args.pickle_dir, file), 'rb') as f:
            or_text, rc_text, recovered_ids = pickle.load(f)

        gt_ids = tokenizer(or_text, return_tensors='pt')['input_ids'][0].tolist()
        recovered_ids = recovered_ids.tolist()

        token_accs.append(get_token_accuracy(recovered_ids, gt_ids))

        rc_tokens = tokenizer.tokenize(rc_text)
        gt_tokens = tokenizer.tokenize(or_text)
        bleus.append(get_bleu_score(rc_tokens, gt_tokens))

        if keywords is not None:
            nerrs.append(get_nerr(rc_text, or_text, keywords))

    print(f"Token Accuracy: {sum(token_accs)/len(token_accs):.4f}")
    print(f"BLEU-4:         {sum(bleus)/len(bleus):.4f}")
    if nerrs:
        print(f"NERR:           {sum(nerrs)/len(nerrs):.4f}")
    else:
        print("NERR:           (skipped — no --keyword-json provided)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle-dir", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--keyword-json", type=str, default=None,
                        help="Path to keyword JSON from get_nerr.py (required for NERR)")
    args = parser.parse_args()
    main(args)
