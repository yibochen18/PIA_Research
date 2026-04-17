import argparse
import csv
import json
import os
import pickle

from flair.data import Sentence
from flair.models import SequenceTagger


def main(args):
    tagger = SequenceTagger.load("flair/ner-english-large")

    keywords = {}
    with open(args.output_file, "w") as f_full:
        for root, dirs, files in os.walk(args.pickle_dir):
            files = sorted(f for f in files if f.endswith('.pkl'))
            for i, file in enumerate(files):
                with open(os.path.join(args.pickle_dir, file), 'rb') as f:
                    or_text, rc_text, tensor = pickle.load(f)
                keyword = []
                sentence = Sentence(or_text)
                tagger.predict(sentence)
                f_full.write("full sentence: {}\n".format(or_text))
                for entity in sentence.get_spans('ner'):
                    f_full.write("sentence {}, keyword {}\n".format(i, entity.text))
                    keyword.append(entity.text)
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
    args = parser.parse_args()
    main(args)
