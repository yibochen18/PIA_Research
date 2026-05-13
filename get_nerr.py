import argparse
import json
import os
import pickle

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


def main(args):
    tok = AutoTokenizer.from_pretrained(args.ner_model)
    model = AutoModelForTokenClassification.from_pretrained(args.ner_model)
    device = 0 if torch.cuda.is_available() else -1
    ner = pipeline("ner", model=model, tokenizer=tok,
                   aggregation_strategy="simple", device=device)

    keywords = {}
    with open(args.output_file, "w") as f_full:
        for root, dirs, files in os.walk(args.pickle_dir):
            files = sorted(f for f in files if f.endswith('.pkl'))
            for i, file in enumerate(files):
                with open(os.path.join(args.pickle_dir, file), 'rb') as f:
                    or_text, rc_text, tensor = pickle.load(f)
                ents = ner(or_text)
                keyword = [or_text[e["start"]:e["end"]] for e in ents]
                f_full.write("full sentence: {}\n".format(or_text))
                for kw in keyword:
                    f_full.write("sentence {}, keyword {}\n".format(i, kw))
                keywords[or_text] = keyword

    with open(args.keyword_json, 'w') as f:
        f.write(json.dumps(keywords))
    print("Keywords saved to {}".format(args.keyword_json))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle-dir", type=str, required=True,
                        help="Directory containing .pkl result files from invert.py")
    parser.add_argument("--keyword-json", type=str, default="keyword.json",
                        help="Output path for the keywords JSON file")
    parser.add_argument("--output-file", type=str, default="full_keywords.txt",
                        help="Output path for the full keyword log")
    parser.add_argument("--ner-model", type=str,
                        default="Jean-Baptiste/roberta-large-ner-english",
                        help="HF NER model. CoNLL-03 PER/LOC/ORG/MISC.")
    args = parser.parse_args()
    main(args)
