"""Utilities for the English-Albanian (SETIMES) translation task."""

import os
import json
import datasets


def preprocess_moses_to_jsonl(data_dir):
    """
    Convert Moses-format parallel text files into JSONL files split into
    train/validation/test.

    Call this once before running the evaluation:
        python utils.py /path/to/data/dir
    """
    en_file = os.path.join(data_dir, "SETIMES.en-sq.en")
    sq_file = os.path.join(data_dir, "SETIMES.en-sq.sq")

    with open(en_file, "r", encoding="utf-8") as f:
        en_lines = f.readlines()
    with open(sq_file, "r", encoding="utf-8") as f:
        sq_lines = f.readlines()

    assert len(en_lines) == len(sq_lines), (
        f"Line count mismatch: {len(en_lines)} EN vs {len(sq_lines)} SQ"
    )

    total = len(en_lines)
    test_size = 2000
    val_size = 2000
    train_end = total - test_size - val_size
    val_end = total - test_size

    splits = {
        "train": (0, train_end),
        "validation": (train_end, val_end),
        "test": (val_end, total),
    }

    for split_name, (start, end) in splits.items():
        out_path = os.path.join(data_dir, f"{split_name}.jsonl")
        count = 0
        with open(out_path, "w", encoding="utf-8") as out:
            for i in range(start, end):
                en = en_lines[i].strip()
                sq = sq_lines[i].strip()
                if en and sq:
                    out.write(json.dumps({"en": en, "sq": sq}, ensure_ascii=False) + "\n")
                    count += 1
        print(f"Wrote {count} examples to {out_path}")


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Clean and prepare translation pairs."""

    def _process_doc(doc):
        return {
            "en": doc["en"].strip(),
            "sq": doc["sq"].strip(),
        }

    return dataset.map(_process_doc)


def bleu_agg(items):
    """
    Aggregate function that computes corpus-level BLEU over all
    (prediction, reference) pairs.

    Each item is a tuple of (prediction: str, reference: str).
    Uses sacrebleu for tokenized BLEU scoring.
    """
    try:
        import sacrebleu
    except ImportError:
        raise ImportError(
            "sacrebleu is required for BLEU evaluation. "
            "Install it with: pip install sacrebleu"
        )

    preds = [item[0] for item in items]
    refs = [[item[1] for item in items]]
    bleu = sacrebleu.corpus_bleu(preds, refs)
    return bleu.score


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python utils.py /path/to/data/dir")
        print("  The directory should contain SETIMES.en-sq.en and SETIMES.en-sq.sq")
        sys.exit(1)
    preprocess_moses_to_jsonl(sys.argv[1])
