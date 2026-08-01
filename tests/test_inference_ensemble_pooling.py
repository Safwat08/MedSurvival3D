"""Cross-fold ensembling pools disjoint held-out sets; it does not average them.

Each fold predicts on its own held-out set, so the union across folds is the full
cohort with every patient scored exactly once. `make_ensemble_outputs` therefore
concatenates along the patient axis. It previously averaged with
`np.stack(...).mean(axis=0)`, which requires every fold to have scored the same
patients: with unequal fold sizes that raises, and with equal ones it silently
averages different patients together.
"""

import numpy as np
import pytest

from medsurvival3d.inference.survival import make_ensemble_outputs

BINS = 5
# 40 patients over 3 folds -> 14/13/13, i.e. deliberately unequal, as KFold produces.
FOLD_RANGES = [(0, 14), (14, 27), (27, 40)]
COHORT = 40


def _fold(lo, hi):
    ids = [f"p{i:02d}" for i in range(lo, hi)]
    n = len(ids)
    rng = np.random.default_rng(lo)
    return {
        "test_outputs": {
            "patient_id": ids,
            "time_bin": np.arange(n) % BINS,
            "time": np.linspace(0.5, 4.5, n),
            "event": np.ones(n, dtype=int),
            "logits": rng.normal(size=(n, BINS)),
            "risk": rng.normal(size=n),
            "pmf": rng.dirichlet(np.ones(BINS), size=n),
            "survival": np.sort(rng.random((n, BINS)))[:, ::-1],
        }
    }


@pytest.fixture
def fold_results():
    return [_fold(lo, hi) for lo, hi in FOLD_RANGES]


def test_unequal_folds_are_the_realistic_case(fold_results):
    """Guards the premise: averaging across folds cannot work on this input."""
    sizes = [len(f["test_outputs"]["patient_id"]) for f in fold_results]
    assert sizes == [14, 13, 13]
    with pytest.raises(ValueError):
        np.stack([f["test_outputs"]["logits"] for f in fold_results], axis=0)


@pytest.mark.parametrize("loss", ["nll", "cox", "soft_logrank", "deephit", "pmf"])
def test_pools_every_patient_exactly_once(fold_results, loss):
    out = make_ensemble_outputs(fold_results, loss)

    assert out["patient_id"] == [f"p{i:02d}" for i in range(COHORT)]
    assert len(set(out["patient_id"])) == COHORT

    for key, value in out.items():
        if isinstance(value, np.ndarray):
            assert value.shape[0] == COHORT, f"{loss}: field '{key}' has {value.shape[0]} rows"


def test_pooled_values_are_untouched_not_averaged(fold_results):
    out = make_ensemble_outputs(fold_results, "cox")
    expected = np.concatenate([f["test_outputs"]["risk"] for f in fold_results])
    np.testing.assert_array_equal(out["risk"], expected)


def test_labels_carry_through_aligned_with_patients(fold_results):
    """Pooled labels must stay row-aligned with pooled patients, not come from fold 0."""
    out = make_ensemble_outputs(fold_results, "cox")
    for field in ("time_bin", "time", "event"):
        expected = np.concatenate([f["test_outputs"][field] for f in fold_results])
        np.testing.assert_array_equal(out[field], expected)


@pytest.mark.parametrize("loss", ["nll", "cox", "soft_logrank", "deephit", "pmf"])
def test_pooled_table_is_labelled_oof_not_test(fold_results, loss):
    """The split label must not read as held-out test performance.

    This table is every fold's held-out set unioned, i.e. the full training cohort
    scored out-of-fold. The label reaches both the `split` column of every row in
    ensemble/test/predictions.csv and the ensemble row of metrics.csv, so calling it
    "test" is what would let someone report these as held-out numbers. Directory
    paths are deliberately not renamed; only the label is.
    """
    out = make_ensemble_outputs(fold_results, loss)
    assert out["split"] == "oof"
