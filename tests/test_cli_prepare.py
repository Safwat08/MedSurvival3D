"""Tests for ``medsurvival3d-prepare``.

Stdlib only, by design. Everything here exercises the layer that decides what the
data *means* — case ids, event polarity, time units, the CSV join — and that layer
deliberately imports no SimpleITK, blosc2 or nnU-Net, so these run on a machine
with no CUDA stack. The volume steps are thin wrappers over code tested elsewhere.
"""

import json

import pytest

from medsurvival3d.cli.prepare import (
    DEFAULT_EVENT_VALUES,
    build_labels,
    classify_event,
    derive_case_id,
    find_incomplete,
    main,
    read_split_ids,
    resolve_id_column,
    scan_nifti_dir,
    to_years,
)

EVENT_VALUES = set(DEFAULT_EVENT_VALUES)


def write_nifti(directory, name):
    """A placeholder volume. Nothing under test reads the bytes."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"")
    return path


def write_csv(path, header, rows):
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# case ids
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("TCGA-02-0003.nii.gz", "TCGA-02-0003"),
        ("TCGA-02-0003.nii", "TCGA-02-0003"),
        ("sub-01_ses-1.nii.gz", "sub-01_ses-1"),
    ],
)
def test_derive_case_id_defaults_to_the_stem(filename, expected):
    assert derive_case_id(filename) == expected


def test_derive_case_id_uses_first_capture_group():
    assert derive_case_id("sub-042_t1c.nii.gz", id_regex=r"(sub-\d+)") == "sub-042"


def test_derive_case_id_uses_whole_match_when_regex_has_no_group():
    assert derive_case_id("scan_UPENN-GBM-00001_11.nii.gz", id_regex=r"UPENN-GBM-\d+") \
        == "UPENN-GBM-00001"


def test_derive_case_id_returns_none_when_regex_misses():
    assert derive_case_id("unrelated.nii.gz", id_regex=r"(sub-\d+)") is None


def test_derive_case_id_strips_modality_token_and_separator():
    assert derive_case_id("patient07_t1c.nii.gz", modality="t1c") == "patient07"
    assert derive_case_id("patient07-FLAIR.nii.gz", modality="flair") == "patient07"


def test_scan_single_channel_is_recursive(tmp_path):
    write_nifti(tmp_path / "a", "case01.nii.gz")
    write_nifti(tmp_path / "b" / "deeper", "case02.nii.gz")

    cases, skipped = scan_nifti_dir(tmp_path)

    assert sorted(cases) == ["case01", "case02"]
    assert all(set(channels) == {0} for channels in cases.values())
    assert skipped == []


def test_scan_multimodal_assigns_channels_in_flag_order(tmp_path):
    for name in ("case01_t1c.nii.gz", "case01_flair.nii.gz"):
        write_nifti(tmp_path, name)

    cases, skipped = scan_nifti_dir(tmp_path, modalities=["t1c", "flair"])

    assert set(cases["case01"]) == {0, 1}
    assert cases["case01"][0].name == "case01_t1c.nii.gz"
    assert cases["case01"][1].name == "case01_flair.nii.gz"
    assert skipped == []


def test_scan_skips_files_matching_no_modality(tmp_path):
    write_nifti(tmp_path, "case01_t1c.nii.gz")
    write_nifti(tmp_path, "case01_seg.nii.gz")

    cases, skipped = scan_nifti_dir(tmp_path, modalities=["t1c"])

    assert set(cases) == {"case01"}
    assert skipped == ["case01_seg.nii.gz"]


def test_scan_skips_ambiguous_modality_rather_than_guessing(tmp_path):
    # Matches both tokens; picking one silently would mislabel a channel.
    write_nifti(tmp_path, "case01_t1_t2.nii.gz")

    cases, skipped = scan_nifti_dir(tmp_path, modalities=["t1", "t2"])

    assert cases == {}
    assert skipped == ["case01_t1_t2.nii.gz"]


def test_find_incomplete_reports_the_missing_channel(tmp_path):
    write_nifti(tmp_path, "case01_t1c.nii.gz")
    write_nifti(tmp_path, "case01_flair.nii.gz")
    write_nifti(tmp_path, "case02_t1c.nii.gz")

    cases, _ = scan_nifti_dir(tmp_path, modalities=["t1c", "flair"])

    assert find_incomplete(cases, 2) == {"case02": [1]}


# --------------------------------------------------------------------------- #
# clinical table
# --------------------------------------------------------------------------- #


def test_resolve_id_column_prefers_the_explicit_flag():
    assert resolve_id_column(["subject_id", "mrn"], id_col="mrn") == "mrn"


def test_resolve_id_column_rejects_a_column_that_is_absent():
    with pytest.raises(KeyError):
        resolve_id_column(["subject_id"], id_col="patient")


def test_resolve_id_column_guesses_case_insensitively():
    assert resolve_id_column(["Patient_ID", "os_days"]) == "Patient_ID"


def test_resolve_id_column_raises_when_nothing_looks_like_an_id():
    with pytest.raises(KeyError, match="--id-col"):
        resolve_id_column(["mrn", "os_days"])


@pytest.mark.parametrize("raw", ["1", "Dead", "DECEASED", "yes", "true"])
def test_classify_event_recognises_observed_events(raw):
    assert classify_event(raw, EVENT_VALUES) == 1


@pytest.mark.parametrize("raw", ["0", "Alive", "no", "", "Unknown"])
def test_classify_event_treats_everything_else_as_censored(raw):
    assert classify_event(raw, EVENT_VALUES) == 0


def test_classify_event_handles_an_inverted_censored_column():
    # A "censored" column is the inverse of event, so its falsy values are the
    # observed ones. No second flag needed.
    censored_col_values = {"0", "no", "false"}
    assert classify_event("no", censored_col_values) == 1
    assert classify_event("yes", censored_col_values) == 0


@pytest.mark.parametrize(
    "raw,unit,expected",
    [("365.25", "days", 1.0), ("24", "months", 2.0), ("3.5", "years", 3.5)],
)
def test_to_years_converts_each_unit(raw, unit, expected):
    assert to_years(raw, unit) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "  ", "NA", "nan", "None", "not-a-number"])
def test_to_years_returns_none_for_unusable_cells(raw):
    assert to_years(raw, "days") is None


# --------------------------------------------------------------------------- #
# the join
# --------------------------------------------------------------------------- #


def test_build_labels_emits_event_and_time_years():
    rows = [{"id": "case01", "t": "730.5", "status": "Dead"}]

    labels, unmatched, unusable, counts = build_labels(
        ["case01"], rows, "id", "t", "days", "status", EVENT_VALUES
    )

    assert labels == {"case01": {"event": 1, "time_years": 2.0}}
    assert unmatched == [] and unusable == []
    assert counts[("Dead", 1)] == 1


def test_build_labels_iterates_case_ids_not_csv_rows():
    # An extra clinical row for a subject with no imaging must not appear.
    rows = [
        {"id": "case01", "t": "1", "status": "Dead"},
        {"id": "case99", "t": "2", "status": "Alive"},
    ]

    labels, unmatched, _, _ = build_labels(
        ["case01"], rows, "id", "t", "years", "status", EVENT_VALUES
    )

    assert set(labels) == {"case01"}
    assert unmatched == []


def test_build_labels_reports_cases_with_no_clinical_row():
    rows = [{"id": "case01", "t": "1", "status": "Dead"}]

    labels, unmatched, _, _ = build_labels(
        ["case01", "case02"], rows, "id", "t", "years", "status", EVENT_VALUES
    )

    assert set(labels) == {"case01"}
    assert unmatched == ["case02"]


def test_build_labels_separates_unusable_times_from_unmatched():
    rows = [{"id": "case01", "t": "", "status": "Dead"}]

    labels, unmatched, unusable, _ = build_labels(
        ["case01"], rows, "id", "t", "years", "status", EVENT_VALUES
    )

    assert labels == {} and unmatched == []
    assert unusable == [("case01", "")]


def test_read_split_ids_unions_train_and_val_across_folds(tmp_path):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps([
        {"train": ["a", "b"], "val": ["c"]},
        {"train": ["a", "c"], "val": ["b"]},
    ]))

    assert read_split_ids(splits) == ["a", "b", "c"]


# --------------------------------------------------------------------------- #
# the command
# --------------------------------------------------------------------------- #


@pytest.fixture
def cohort(tmp_path):
    """Three cases with matching clinical rows, one of them censored."""
    nifti = tmp_path / "raw"
    for case in ("case01", "case02", "case03"):
        write_nifti(nifti, f"{case}.nii.gz")

    csv_path = write_csv(
        tmp_path / "clinical.csv",
        ["subject_id", "os_days", "vital_status"],
        [("case01", 365.25, "Dead"), ("case02", 730.5, "Alive"), ("case03", 1096, "Dead")],
    )
    return nifti, csv_path, tmp_path / "ds"


def base_args(cohort):
    nifti, csv_path, out = cohort
    return [
        "--nifti-dir", str(nifti), "--csv", str(csv_path), "--out", str(out),
        "--time-col", "os_days", "--time-unit", "days",
        "--event-col", "vital_status", "--event-values", "Dead",
    ]


def test_dry_run_reports_and_writes_nothing(cohort, capsys):
    _, _, out = cohort

    assert main(base_args(cohort) + ["--dry-run"]) == 0

    report = capsys.readouterr().out
    assert "matched: 3/3 case ids" in report
    assert "events observed: 2/3" in report
    assert not out.exists()


def test_dry_run_flags_an_all_one_polarity_as_suspicious(cohort, capsys):
    # --event-values covering both labels makes every case an "event".
    args = base_args(cohort)
    args[args.index("Dead")] = "Dead,Alive"

    assert main(args + ["--dry-run"]) == 0
    assert "WARNING: every case has the same event value" in capsys.readouterr().out


def test_unmatched_case_fails_before_any_preprocessing(tmp_path, capsys):
    nifti = tmp_path / "raw"
    write_nifti(nifti, "case01.nii.gz")
    write_nifti(nifti, "typo_case02.nii.gz")
    csv_path = write_csv(tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead")])

    code = main([
        "--nifti-dir", str(nifti), "--csv", str(csv_path), "--out", str(tmp_path / "ds"),
        "--time-col", "t", "--event-col", "st",
    ])

    assert code == 1
    assert "typo_case02" in capsys.readouterr().err


def test_allow_missing_drops_unmatched_cases_instead_of_failing(tmp_path, capsys):
    nifti = tmp_path / "raw"
    write_nifti(nifti, "case01.nii.gz")
    write_nifti(nifti, "typo_case02.nii.gz")
    csv_path = write_csv(tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead")])

    code = main([
        "--nifti-dir", str(nifti), "--csv", str(csv_path), "--out", str(tmp_path / "ds"),
        "--time-col", "t", "--event-col", "st", "--allow-missing", "--dry-run",
    ])

    assert code == 0
    assert "would write 1 .b2nd" in capsys.readouterr().out


def test_incomplete_modalities_fail_before_preprocessing(tmp_path, capsys):
    nifti = tmp_path / "raw"
    write_nifti(nifti, "case01_t1c.nii.gz")
    write_nifti(nifti, "case01_flair.nii.gz")
    write_nifti(nifti, "case02_t1c.nii.gz")
    csv_path = write_csv(
        tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead"), ("case02", 2, "Dead")]
    )

    code = main([
        "--nifti-dir", str(nifti), "--csv", str(csv_path), "--out", str(tmp_path / "ds"),
        "--time-col", "t", "--event-col", "st", "--modalities", "t1c,flair",
    ])

    assert code == 1
    assert "missing modalities" in capsys.readouterr().err


def test_missing_time_column_names_the_available_columns(cohort, capsys):
    args = base_args(cohort)
    args[args.index("os_days")] = "survival_days"

    assert main(args + ["--dry-run"]) == 2
    assert "survival_days" in capsys.readouterr().err


def test_empty_nifti_dir_is_an_error_not_an_empty_dataset(tmp_path, capsys):
    (tmp_path / "raw").mkdir()
    csv_path = write_csv(tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead")])

    code = main([
        "--nifti-dir", str(tmp_path / "raw"), "--csv", str(csv_path),
        "--out", str(tmp_path / "ds"), "--time-col", "t", "--event-col", "st",
    ])

    assert code == 2
    assert "found no cases" in capsys.readouterr().err


def test_skip_preprocess_takes_case_ids_from_splits_json(tmp_path, capsys):
    out = tmp_path / "ds"
    out.mkdir()
    (out / "splits.json").write_text(json.dumps([{"train": ["case01"], "val": ["case02"]}]))
    csv_path = write_csv(
        tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead"), ("case02", 2, "Alive")]
    )

    code = main([
        "--nifti-dir", str(tmp_path / "absent"), "--csv", str(csv_path), "--out", str(out),
        "--time-col", "t", "--event-col", "st", "--event-values", "Dead", "--skip-preprocess",
    ])

    assert code == 0
    labels = json.loads((out / "survival_labels.json").read_text())
    assert labels == {
        "case01": {"event": 1, "time_years": 1.0},
        "case02": {"event": 0, "time_years": 2.0},
    }


def test_printed_train_hint_is_runnable(tmp_path, capsys):
    """The hint must carry the two overrides a bare `data=survival` run needs.

    `survival.yaml` has no `survival_loss` block, so the loss must be appended with
    '+' or Hydra raises "Key 'survival_loss' is not in struct"; and its
    `data.patch_size` of [160,192,192] exceeds the crop written here.
    """
    out = tmp_path / "ds"
    out.mkdir()
    (out / "splits.json").write_text(json.dumps([{"train": ["case01"], "val": ["case02"]}]))
    csv_path = write_csv(
        tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead"), ("case02", 2, "Alive")]
    )

    main([
        "--nifti-dir", str(tmp_path), "--csv", str(csv_path), "--out", str(out),
        "--time-col", "t", "--event-col", "st", "--skip-preprocess",
        "--patch-size", "96", "96", "96",
    ])

    hint = capsys.readouterr().out
    assert "+model.survival_loss.name=nll" in hint
    assert "data.patch_size=[96,96,96]" in hint


def test_skip_preprocess_without_splits_json_is_an_error(tmp_path, capsys):
    csv_path = write_csv(tmp_path / "c.csv", ["subject_id", "t", "st"], [("case01", 1, "Dead")])

    code = main([
        "--nifti-dir", str(tmp_path), "--csv", str(csv_path), "--out", str(tmp_path / "ds"),
        "--time-col", "t", "--event-col", "st", "--skip-preprocess",
    ])

    assert code == 2
    assert "needs an existing" in capsys.readouterr().err
