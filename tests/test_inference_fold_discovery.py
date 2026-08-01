"""`folds` defaults to whatever fold directories actually exist under `exp_dir`.

Inference used to default to `folds: [0, 1, 2, 3, 4]`. A run with fewer folds died
in `select_best_checkpoint` on the first missing directory — but only *after* the
earlier folds had loaded their checkpoints, run full forward passes over the
cohort, and written their per-fold predictions. `metrics.csv` and the ensemble are
written after the loop, so the crash discarded exactly the outputs the run was for.
"""

from medsurvival3d.inference.survival import discover_folds


def _make_run(root, fold_dir_names):
    """A run-id directory: config.yaml beside one directory per trained fold."""
    (root / "config.yaml").write_text("{}\n")
    for name in fold_dir_names:
        fold_dir = root / name
        fold_dir.mkdir()
        (fold_dir / "epoch=00-Val_C-index=0.5000.ckpt").write_bytes(b"")
    return root


def test_bare_integer_fold_dirs(tmp_path):
    _make_run(tmp_path, ["0", "1", "2"])
    assert discover_folds(tmp_path) == [0, 1, 2]


def test_fold_prefixed_dirs(tmp_path):
    # _fold_dir accepts `fold_<k>` as well as `<k>`, so discovery must too.
    _make_run(tmp_path, ["fold_0", "fold_1"])
    assert discover_folds(tmp_path) == [0, 1]


def test_sorted_numerically_not_lexically(tmp_path):
    # Lexical sort would give [0, 10, 2] and run the folds out of order.
    _make_run(tmp_path, ["0", "2", "10"])
    assert discover_folds(tmp_path) == [0, 2, 10]


def test_ignores_non_fold_entries(tmp_path):
    _make_run(tmp_path, ["0", "1"])
    (tmp_path / "ensemble").mkdir()
    (tmp_path / "notes.txt").write_text("not a fold")
    assert discover_folds(tmp_path) == [0, 1]


def test_missing_exp_dir_is_empty_not_an_error(tmp_path):
    # The caller turns [] into a message naming exp_dir; an OSError here would
    # surface as a stack trace instead.
    assert discover_folds(tmp_path / "does-not-exist") == []
