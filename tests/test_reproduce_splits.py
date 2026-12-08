"""Checks that the released splits are exactly reproducible from the released duplicate clusters, and that the
properties claimed in the paper hold. Runs on CPU in seconds:  python -m pytest -q   (or: python tests/test_reproduce_splits.py)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pv_pipeline as pp  # noqa: E402

SPL = ROOT / "results" / "splits"
IDX = pd.read_csv(SPL / "image_index.csv.gz")


def _split(k):
    return np.load(SPL / f"split{k}.npy")


def test_splits_reproduce_exactly_from_clusters():
    for k in (0, 1, 2):
        s = pp.make_split(IDX["cluster"].values, IDX["label"].values, seed=1000 + k, rule=pp.SPLIT_RULE)
        assert np.array_equal(s, _split(k)), f"split{k} cannot be reproduced"


def test_index_matches_saved_split_files():
    for k in (0, 1, 2):
        assert np.array_equal(IDX[f"split{k}"].values, _split(k))


def test_no_cluster_spans_two_partitions():
    for k in (0, 1, 2):
        n = IDX.groupby("cluster")[f"split{k}"].nunique()
        assert (n > 1).sum() == 0


def test_split_sizes_match_paper():
    s = _split(0)
    assert [int((s == v).sum()) for v in (0, 1, 2)] == [37965, 5450, 10890]
    assert [int((_split(1) == v).sum()) for v in (0, 1, 2)] == [37973, 5450, 10882]
    assert [int((_split(2) == v).sum()) for v in (0, 1, 2)] == [37975, 5449, 10881]


def test_every_class_has_about_20_percent_in_test():
    for k in (0, 1, 2):
        share = (IDX[f"split{k}"] == 2).groupby(IDX["label"]).mean()
        assert share.min() >= 0.199 and share.max() <= 0.211


def test_largest_cluster_is_all_soybean_healthy_and_in_training():
    sizes = IDX["cluster"].value_counts()
    big = IDX[IDX["cluster"] == sizes.index[0]]
    assert len(big) == 3483 and set(big["class"]) == {"Soybean___healthy"}
    assert all((big[f"split{k}"] == 0).all() for k in (0, 1, 2))


def test_saved_difficulty_scores_are_aligned_with_split0_train_images():
    train_idx = np.where(_split(0) == 0)[0]
    files = sorted((ROOT / "results" / "scores").glob("*.scores.npz"))
    assert len(files) == 12
    for f in files:
        z = np.load(f)
        assert np.array_equal(z["train_idx"].astype(np.int64), train_idx)
        assert all(len(z[k]) == len(train_idx) for k in ("aum", "forget", "el2n", "loss", "entropy"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
