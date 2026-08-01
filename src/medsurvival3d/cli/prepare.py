"""``medsurvival3d-prepare`` — raw NIfTI + clinical CSV -> training-ready dataset.

``medsurvival3d-train`` reads preprocessed Blosc2 volumes and two JSON sidecars.
Producing them used to mean writing four throwaway scripts (staging, brain masks,
preprocessing, labels), three of which existed only as code blocks in the tutorial.
This command is those four steps.

    medsurvival3d-prepare --nifti-dir RAW --csv clinical.csv --out DS \\
        --time-col os_days --time-unit days \\
        --event-col vital_status --event-values Dead

Everything that decides *what the data means* — case ids, time units, which values
count as an observed event — is validated and printed before a single volume is
read, because those mistakes are otherwise silent. An inverted event column trains
to completion and reports a plausible C-index; a case-id mismatch surfaces as a
``KeyError`` inside a DataLoader worker long after preprocessing has finished.

Module scope stays free of SimpleITK/blosc2/nnU-Net: they are imported inside the
functions that touch volumes, so the validation layer (and ``--dry-run``) runs
anywhere, including machines with no CUDA stack.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

#: Divisor taking a raw follow-up time to years.
TIME_DIVISOR = {"days": 365.25, "months": 12.0, "years": 1.0}

#: Raw values (lowercased) taken to mean "the event was observed".
DEFAULT_EVENT_VALUES = ("1", "true", "yes", "dead", "deceased", "event", "1:deceased")

#: Tried in order when ``--id-col`` is not given.
ID_COL_CANDIDATES = ("subject_id", "case_id", "patient_id", "case", "id")

NIFTI_SUFFIXES = (".nii.gz", ".nii")


# --------------------------------------------------------------------------- #
# case ids
# --------------------------------------------------------------------------- #


def strip_nifti_suffix(name: str) -> str:
    for suffix in NIFTI_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def derive_case_id(filename: str, id_regex: str | None = None,
                   modality: str | None = None) -> str | None:
    """Reduce a NIfTI filename to the case id used everywhere downstream.

    ``id_regex`` wins when given: its first capture group is the id, or the whole
    match when it has no groups. Otherwise a modality token is stripped along with
    any adjacent separator, and failing that the bare filename stem is the id.
    """
    stem = strip_nifti_suffix(filename)

    if id_regex is not None:
        match = re.search(id_regex, stem)
        if match is None:
            return None
        return match.group(1) if match.groups() else match.group(0)

    if modality is not None:
        stripped = re.sub(rf"[_-]?{re.escape(modality)}", "", stem, flags=re.IGNORECASE)
        return stripped.strip("_-") or None

    return stem or None


def scan_nifti_dir(nifti_dir, id_regex=None, modalities=None):
    """Map every NIfTI under ``nifti_dir`` to ``{case_id: {channel: path}}``.

    Returns ``(cases, skipped)``. A file is skipped when its modality is ambiguous
    (it matches zero or several of ``modalities``), when ``id_regex`` does not
    match it, or when it would be a second file for a channel already claimed.
    """
    root = Path(nifti_dir)
    paths = sorted(p for p in root.rglob("*") if p.name.endswith(NIFTI_SUFFIXES))

    cases: dict[str, dict[int, Path]] = {}
    skipped: list[str] = []

    for path in paths:
        if modalities:
            hits = [(i, m) for i, m in enumerate(modalities) if m.lower() in path.name.lower()]
            if len(hits) != 1:
                skipped.append(path.name)
                continue
            channel, modality = hits[0]
        else:
            channel, modality = 0, None

        case_id = derive_case_id(path.name, id_regex, modality)
        if not case_id:
            skipped.append(path.name)
            continue

        channels = cases.setdefault(case_id, {})
        if channel in channels:
            skipped.append(path.name)
            continue
        channels[channel] = path

    return cases, skipped


def find_incomplete(cases, n_channels: int):
    """Case ids missing at least one modality, with the channels they lack."""
    return {
        case_id: sorted(set(range(n_channels)) - set(channels))
        for case_id, channels in cases.items()
        if len(channels) != n_channels
    }


# --------------------------------------------------------------------------- #
# clinical table
# --------------------------------------------------------------------------- #


def read_clinical(csv_path):
    """Read the CSV into dicts, stripping whitespace from headers and values."""
    with open(csv_path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path} has no header row")
        fieldnames = [name.strip() for name in reader.fieldnames]
        rows = [
            {name.strip(): (value.strip() if isinstance(value, str) else value)
             for name, value in row.items() if name is not None}
            for row in reader
        ]
    return fieldnames, rows


def resolve_id_column(fieldnames, id_col=None) -> str:
    """Pick the subject-identifier column, explicitly or by convention."""
    if id_col is not None:
        if id_col not in fieldnames:
            raise KeyError(
                f"--id-col {id_col!r} is not a column in the CSV. Columns: {fieldnames}"
            )
        return id_col

    lowered = {name.lower(): name for name in fieldnames}
    for candidate in ID_COL_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]

    raise KeyError(
        "Could not guess the id column (tried "
        f"{', '.join(ID_COL_CANDIDATES)}). Pass --id-col. Columns: {fieldnames}"
    )


def classify_event(raw, event_values) -> int:
    """1 when ``raw`` names an observed event, 0 otherwise.

    Anything outside ``event_values`` is censored. That keeps a "censored"-style
    column usable without a second flag: name its falsy values as the event
    values, e.g. ``--event-col censored --event-values 0,no,false``.
    """
    return 1 if str(raw).strip().lower() in event_values else 0


def to_years(raw, unit) -> float | None:
    """Follow-up time in years, or None when the cell is blank or non-numeric."""
    text = str(raw).strip()
    if not text or text.lower() in {"na", "nan", "none", "null"}:
        return None
    try:
        return float(text) / TIME_DIVISOR[unit]
    except ValueError:
        return None


def build_labels(case_ids, rows, id_field, time_col, time_unit, event_col, event_values):
    """Join preprocessed case ids against the clinical table.

    Iterates ``case_ids`` rather than the CSV, so the keys written are exactly the
    ones training will look up. Returns the label dict plus everything the report
    needs: ids with no clinical row, ids whose time cell was unusable, and a count
    of each distinct raw event value with the label it was given.
    """
    by_id = {}
    for row in rows:
        key = str(row.get(id_field, "")).strip()
        if key and key not in by_id:
            by_id[key] = row

    labels: dict[str, dict] = {}
    unmatched: list[str] = []
    unusable: list[tuple[str, str]] = []
    event_counts: Counter = Counter()

    for case_id in case_ids:
        row = by_id.get(case_id)
        if row is None:
            unmatched.append(case_id)
            continue

        years = to_years(row.get(time_col, ""), time_unit)
        if years is None:
            unusable.append((case_id, str(row.get(time_col, ""))))
            continue

        raw_event = str(row.get(event_col, "")).strip()
        event = classify_event(raw_event, event_values)
        event_counts[(raw_event, event)] += 1

        labels[case_id] = {"event": event, "time_years": round(years, 4)}

    return labels, unmatched, unusable, event_counts


# --------------------------------------------------------------------------- #
# volume steps (heavy deps, imported lazily)
# --------------------------------------------------------------------------- #


def stage_nnraw(cases, nnraw_dir):
    """Symlink each source volume into nnU-Net raw layout, returning imagesTr.

    The link is always named ``.nii.gz`` even for a plain ``.nii`` source: the
    preprocessing filename patterns require that suffix while the reader detects
    gzip from file contents, so this avoids recompressing the cohort.
    """
    images_dir = Path(nnraw_dir) / "imagesTr"
    images_dir.mkdir(parents=True, exist_ok=True)

    for case_id, channels in cases.items():
        for channel, source in channels.items():
            link = images_dir / f"{case_id}_{channel:04d}.nii.gz"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(Path(source).resolve())

    return images_dir


def make_nonzero_masks(images_dir, masks_dir):
    """Derive a brain mask per case from nonzero voxels of channel 0.

    Only valid for already skull-stripped input. Without any mask the whole volume
    is squeezed to ``patch_size`` instead of cropped, which distorts the anatomy.
    """
    import numpy as np
    import SimpleITK as sitk

    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(Path(images_dir).glob("*_0000.nii.gz")):
        image = sitk.ReadImage(str(path))
        mask = sitk.GetImageFromArray((sitk.GetArrayFromImage(image) > 0).astype(np.uint8))
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(masks_dir / path.name.replace(".nii.gz", "_bet.nii.gz")))


def make_hdbet_masks(nnraw_dir):
    from medsurvival3d.data.preprocessing.datasets.template_brain_preprocessing import (
        hd_bet_predict,
    )

    hd_bet_predict(str(nnraw_dir))


def run_preprocessing(nnraw_dir, images_out, spacing, patch_size, brain_extract,
                      workers, folds):
    from medsurvival3d.data.preprocessing.datasets.template_brain_preprocessing import (
        load_crop_brainextract_normalize_images,
    )

    load_crop_brainextract_normalize_images(
        in_folder=str(nnraw_dir),
        out_folder=str(images_out),
        target_spacing=list(spacing),
        patch_size=list(patch_size),
        brain_extract=brain_extract,
        num_workers=workers,
        n_splits=folds,
    )


def read_split_ids(splits_path):
    """Every case id appearing in any fold of a splits file."""
    folds = json.loads(Path(splits_path).read_text())
    return sorted({
        case_id
        for fold in folds
        for key in ("train", "val")
        for case_id in fold.get(key, [])
    })


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #


def _sample(items, limit=5) -> str:
    """``a, b, c (+7 more)`` — enough to recognise the problem, not a wall of ids."""
    shown = ", ".join(str(item) for item in items[:limit])
    return shown + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def format_report(case_ids, skipped, incomplete, csv_path, id_field, n_rows,
                  labels, unmatched, unusable, event_counts, time_unit):
    out = []
    add = out.append

    add(f"  nifti-dir: {len(case_ids)} case ids")
    if case_ids:
        add(f"    {_sample(case_ids, 3)}")
    if skipped:
        add(f"    skipped {len(skipped)} file(s): {_sample(skipped, 3)}")
    if incomplete:
        add(f"    INCOMPLETE {len(incomplete)} case(s) missing modalities:")
        for case_id, missing in list(incomplete.items())[:5]:
            add(f"      {case_id} missing channel(s) {missing}")

    add(f"  csv: {n_rows} rows, id column {id_field!r}")
    matched = len(case_ids) - len(unmatched)
    add(f"  matched: {matched}/{len(case_ids)} case ids")
    if unmatched:
        add(f"    UNMATCHED: {_sample(unmatched)}")
    if unusable:
        add(f"    unusable time value in {len(unusable)} case(s): "
            + ", ".join(f"{cid}={val!r}" for cid, val in unusable[:3]))

    if event_counts:
        add("  event mapping")
        for (raw, event), count in sorted(event_counts.items(), key=lambda kv: -kv[1]):
            add(f"    {raw!r:>16} -> {event}   ({count} cases)")
        observed = sum(c for (_, e), c in event_counts.items() if e == 1)
        total = sum(event_counts.values())
        pct = 100.0 * observed / total if total else 0.0
        add(f"  events observed: {observed}/{total} ({pct:.1f}%)")
        if total and observed in (0, total):
            add("    WARNING: every case has the same event value. If that is not "
                "real, --event-values is inverted or names the wrong column.")

    times = sorted(entry["time_years"] for entry in labels.values())
    if times:
        median = times[len(times) // 2]
        add(f"  time_years (from {time_unit}): min {times[0]:.2f}  "
            f"median {median:.2f}  max {times[-1]:.2f}")

    return "\n".join(out)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser():
    parser = argparse.ArgumentParser(
        prog="medsurvival3d-prepare",
        description="Convert a folder of NIfTI volumes plus a clinical CSV into the "
                    "layout medsurvival3d-train reads.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--nifti-dir", required=True,
                        help="Directory of source .nii/.nii.gz volumes, searched recursively.")
    parser.add_argument("--csv", required=True, help="Clinical table with time and event columns.")
    parser.add_argument("--out", required=True,
                        help="Dataset root to create; becomes data.module.data_root_dir.")

    parser.add_argument("--image-dir", default="images_b2nd",
                        help="Name of the .b2nd subdirectory inside --out.")
    parser.add_argument("--id-regex", default=None,
                        help="Regex applied to the filename stem; first capture group is "
                             "the case id. Default is the whole stem.")
    parser.add_argument("--modalities", default=None,
                        help="Comma-separated modality tokens for multi-channel input, in "
                             "channel order, e.g. t1c,flair. Default is single channel.")

    parser.add_argument("--id-col", default=None,
                        help=f"CSV subject id column. Default tries {', '.join(ID_COL_CANDIDATES)}.")
    parser.add_argument("--time-col", required=True, help="CSV follow-up time column.")
    parser.add_argument("--time-unit", default="years", choices=sorted(TIME_DIVISOR),
                        help="Unit of --time-col.")
    parser.add_argument("--event-col", required=True, help="CSV event/censoring column.")
    parser.add_argument("--event-values", default=",".join(DEFAULT_EVENT_VALUES),
                        help="Comma-separated values meaning the event was OBSERVED; "
                             "case-insensitive. Anything else is censored.")

    parser.add_argument("--spacing", nargs=3, type=float, default=[1.0, 1.0, 1.0],
                        metavar=("X", "Y", "Z"), help="Target voxel spacing in mm.")
    parser.add_argument("--patch-size", nargs=3, type=int, default=[128, 128, 128],
                        metavar=("X", "Y", "Z"),
                        help="Preprocessed crop size; must be >= the training data.patch_size.")
    parser.add_argument("--brain-mask", default="nonzero", choices=("nonzero", "hdbet", "none"),
                        help="nonzero suits already skull-stripped input; hdbet runs HD-BET; "
                             "none skips masking and squeezes the volume instead of cropping.")
    parser.add_argument("--folds", type=int, default=5,
                        help="Cross-validation folds in splits.json; must equal data.cv.k.")
    parser.add_argument("--workers", type=int, default=4, help="Preprocessing worker processes.")

    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and report, then stop without writing anything.")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Rebuild survival_labels.json only, reusing the existing .b2nd "
                             "files and splits.json under --out.")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Continue when some cases have no clinical row, omitting them "
                             "from the label file, instead of failing.")

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    out_root = Path(args.out)
    images_out = out_root / args.image_dir
    splits_path = out_root / "splits.json"
    labels_path = out_root / "survival_labels.json"

    modalities = [m.strip() for m in args.modalities.split(",")] if args.modalities else None
    event_values = {v.strip().lower() for v in args.event_values.split(",") if v.strip()}
    n_channels = len(modalities) if modalities else 1

    # Case ids. After a preprocessing run they are settled in splits.json, so
    # --skip-preprocess reads them back rather than re-deriving them from filenames.
    if args.skip_preprocess:
        if not splits_path.is_file():
            print(f"error: --skip-preprocess needs an existing {splits_path}", file=sys.stderr)
            return 2
        case_ids = read_split_ids(splits_path)
        cases, skipped, incomplete = {}, [], {}
    else:
        if not Path(args.nifti_dir).is_dir():
            print(f"error: --nifti-dir {args.nifti_dir} is not a directory", file=sys.stderr)
            return 2
        cases, skipped = scan_nifti_dir(args.nifti_dir, args.id_regex, modalities)
        incomplete = find_incomplete(cases, n_channels)
        case_ids = sorted(cases)

    if not case_ids:
        print("error: found no cases. Check --nifti-dir, --id-regex and --modalities.",
              file=sys.stderr)
        return 2

    try:
        fieldnames, rows = read_clinical(args.csv)
        id_field = resolve_id_column(fieldnames, args.id_col)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for column in (args.time_col, args.event_col):
        if column not in fieldnames:
            print(f"error: column {column!r} is not in the CSV. Columns: {fieldnames}",
                  file=sys.stderr)
            return 2

    labels, unmatched, unusable, event_counts = build_labels(
        case_ids, rows, id_field, args.time_col, args.time_unit,
        args.event_col, event_values,
    )

    print(format_report(case_ids, skipped, incomplete, args.csv, id_field, len(rows),
                        labels, unmatched, unusable, event_counts, args.time_unit))

    # Both messages name the offending ids rather than only counting them: the
    # report above goes to stdout, so a run whose stdout is redirected would
    # otherwise leave stderr saying how many cases broke but not which.
    if incomplete and not args.skip_preprocess:
        print(f"\nerror: {len(incomplete)} case(s) are missing modalities "
              f"({_sample(sorted(incomplete))}); preprocessing would fail on them. "
              "Fix the inputs or narrow --modalities.", file=sys.stderr)
        return 1

    if unmatched and not args.allow_missing:
        print(f"\nerror: {len(unmatched)} case(s) have no clinical row "
              f"({_sample(unmatched)}). Training would raise a KeyError on them "
              "mid-run. Fix the id mapping (--id-col, --id-regex) or pass "
              "--allow-missing to drop them.", file=sys.stderr)
        return 1

    if not labels:
        print("\nerror: no usable labels were produced.", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"\n  dry run: would write {len(labels)} .b2nd + labels + "
              f"{args.folds}-fold splits to {out_root}")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_preprocess:
        nnraw_dir = out_root / "nnraw"
        print(f"\nstaging {sum(len(c) for c in cases.values())} volume(s) -> {nnraw_dir}")
        images_dir = stage_nnraw(cases, nnraw_dir)

        if args.brain_mask == "nonzero":
            print("deriving nonzero brain masks")
            make_nonzero_masks(images_dir, nnraw_dir / "masks")
        elif args.brain_mask == "hdbet":
            print("running HD-BET brain extraction")
            make_hdbet_masks(nnraw_dir)

        print(f"preprocessing {len(case_ids)} case(s) -> {images_out}")
        run_preprocessing(nnraw_dir, images_out, args.spacing, args.patch_size,
                          brain_extract=args.brain_mask != "none",
                          workers=args.workers, folds=args.folds)

        # load_crop_brainextract_normalize_images drops splits.json beside the
        # volumes, but data/survival.yaml looks for it at the dataset root. Move it
        # so the shipped config resolves without a split_file override.
        produced = images_out / "splits.json"
        if produced.is_file():
            produced.replace(splits_path)

    labels_path.write_text(json.dumps(labels, indent=2))
    print(f"wrote {len(labels)} labels -> {labels_path}")

    # data=survival ships without a survival_loss block, so the loss has to be
    # appended with '+' rather than overridden; and data.patch_size defaults to
    # [160,192,192], larger than the crop written here. A hint missing either is a
    # command that fails on the user's first try.
    patch = ",".join(str(size) for size in args.patch_size)
    print(
        "\ndone. train with:\n"
        f"  medsurvival3d-train data=survival \\\n"
        f"    data.module.data_root_dir={out_root} \\\n"
        f"    data.module.image_dir={args.image_dir} \\\n"
        f"    data.cv.k={args.folds} \\\n"
        f"    data.patch_size=[{patch}] \\\n"
        f"    +model.survival_loss.name=nll \\\n"
        f"    model.chpt_path=/path/to/checkpoint_final.pth"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
