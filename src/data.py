"""Muat dan pra-proses SciEntsBank (SemEval-2013 Task 7)."""
import pandas as pd

SUMBER = "https://huggingface.co/datasets/nkazi/SciEntsBank/resolve/main/data/{}-00001.parquet"
BERKAS = {"train": "train", "UA": "test-ua", "UQ": "test-uq", "UD": "test-ud"}
LABEL_5 = ["correct", "contradictory", "partially_correct_incomplete", "irrelevant", "non_domain"]
LABEL_3 = ["correct", "contradictory", "incorrect"]


def muat(sumber=SUMBER):
    """Kembalikan dict berisi DataFrame train, UA, UQ, dan UD dengan label 5-way dan 3-way."""
    data = {}
    for nama, berkas in BERKAS.items():
        d = pd.read_parquet(sumber.format(berkas))
        d["label_5"] = d["label"].map(dict(enumerate(LABEL_5)))
        # Partially correct, irrelevant, dan non-domain digabung menjadi incorrect
        d["label"] = d["label_5"].where(d["label_5"].isin(LABEL_3), "incorrect")
        data[nama] = d
    return data


def ke_2way(label):
    """Semua label selain correct menjadi incorrect."""
    return ["correct" if x == "correct" else "incorrect" for x in label]
