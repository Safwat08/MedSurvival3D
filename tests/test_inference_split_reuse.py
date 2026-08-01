"""val and test resolve to the same held-out ids, so inference must not run twice.

_load_split_ids aliases 'test' to this fold's 'val' set on purpose — the pooled
ensemble depends on folds having disjoint held-out sets. That makes the second
inference pass in run_fold pure duplicated work: identical ids, identical transforms,
identical outputs. This pins that the model is only asked once.
"""

import numpy as np

from medsurvival3d.inference.survival import (
    _reuse_outputs_for_split,
    _splits_are_identical,
)


class _Dataset:
    def __init__(self, ids):
        self.img_files = list(ids)


def test_identical_id_lists_are_detected():
    assert _splits_are_identical(_Dataset(["a", "b"]), _Dataset(["a", "b"]))


def test_different_id_lists_are_not_identical():
    assert not _splits_are_identical(_Dataset(["a", "b"]), _Dataset(["a", "c"]))


def test_order_matters_because_rows_are_positional():
    # Prediction rows are written positionally, so a reordered list is not safe
    # to reuse even though it holds the same patients.
    assert not _splits_are_identical(_Dataset(["a", "b"]), _Dataset(["b", "a"]))


def test_missing_attribute_is_treated_as_not_identical():
    assert not _splits_are_identical(object(), object())


def _val_outputs():
    return {"split": "val", "risk": np.array([0.1, 0.2]), "time": np.array([1.0, 2.0])}


def test_reused_pass_is_relabelled_to_the_target_split():
    # run_split_inference stamps the producing split into its result, so an
    # un-relabelled reuse writes "val" into the test CSV's split column.
    reused = _reuse_outputs_for_split(_val_outputs(), "test")

    assert reused["split"] == "test"


def test_reused_pass_carries_every_other_field_unchanged():
    source = _val_outputs()

    reused = _reuse_outputs_for_split(source, "test")

    assert set(reused) == set(source)
    for key in ("risk", "time"):
        assert np.array_equal(reused[key], source[key]), key


def test_reuse_copies_so_later_in_place_writes_do_not_leak():
    # run_fold rewrites outputs["risk"] in place for cox/soft_logrank; the val and
    # test entries must stay independent dicts.
    source = _val_outputs()

    reused = _reuse_outputs_for_split(source, "test")
    reused["risk"] = np.array([9.9, 9.9])

    assert np.array_equal(source["risk"], np.array([0.1, 0.2]))
