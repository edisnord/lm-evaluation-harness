"""Custom HuggingFace dataset loading script for SETIMES EN-SQ Moses format."""

import os
import datasets

_DESCRIPTION = """\
SETIMES English-Albanian parallel corpus in Moses format, from OPUS.
A parallel corpus of news articles in Balkan languages, originally
extracted from http://www.setimes.com.
"""

_CITATION = """\
@inproceedings{tiedemann2012parallel,
  title={Parallel Data, Tools and Interfaces in OPUS},
  author={Tiedemann, J{\"o}rg},
  booktitle={Proceedings of the 8th International Conference on Language
             Resources and Evaluation (LREC 2012)},
  year={2012}
}
"""


class SetimesEnSqConfig(datasets.BuilderConfig):
    def __init__(self, data_dir=None, **kwargs):
        super().__init__(**kwargs)
        self.data_dir = data_dir


class SetimesEnSq(datasets.GeneratorBasedBuilder):
    """SETIMES EN-SQ parallel corpus."""

    BUILDER_CONFIG_CLASS = SetimesEnSqConfig

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features(
                {
                    "en": datasets.Value("string"),
                    "sq": datasets.Value("string"),
                }
            ),
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager):
        data_dir = self.config.data_dir
        en_file = os.path.join(data_dir, "SETIMES.en-sq.en")
        sq_file = os.path.join(data_dir, "SETIMES.en-sq.sq")

        return [
            # Use last 2000 lines as test, preceding 2000 as validation,
            # rest as training.
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={"en_file": en_file, "sq_file": sq_file, "split": "train"},
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "en_file": en_file,
                    "sq_file": sq_file,
                    "split": "validation",
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={"en_file": en_file, "sq_file": sq_file, "split": "test"},
            ),
        ]

    def _generate_examples(self, en_file, sq_file, split):
        with open(en_file, "r", encoding="utf-8") as f_en, open(
            sq_file, "r", encoding="utf-8"
        ) as f_sq:
            en_lines = f_en.readlines()
            sq_lines = f_sq.readlines()

        assert len(en_lines) == len(sq_lines), (
            f"Mismatch: {len(en_lines)} EN lines vs {len(sq_lines)} SQ lines"
        )

        total = len(en_lines)
        test_size = 2000
        val_size = 2000
        train_end = total - test_size - val_size
        val_end = total - test_size

        if split == "train":
            start, end = 0, train_end
        elif split == "validation":
            start, end = train_end, val_end
        else:  # test
            start, end = val_end, total

        idx = 0
        for i in range(start, end):
            en_text = en_lines[i].strip()
            sq_text = sq_lines[i].strip()
            if en_text and sq_text:
                yield idx, {"en": en_text, "sq": sq_text}
                idx += 1
