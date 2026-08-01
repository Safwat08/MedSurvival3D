import csv
import json
import math
import os
import re
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
except ModuleNotFoundError:
    hydra = None
    instantiate = None
    OmegaConf = None

try:
    from medsurvival3d.cli._resolvers import make_omegaconf_resolvers
except ModuleNotFoundError:
    make_omegaconf_resolvers = None

import matplotlib.pyplot as plt
from medsurvival3d.evaluation.metrics import integrated_brier_score
from medsurvival3d.models.losses import (
    hazard_to_survival,
    logits_to_hazard,
    survival_to_time,
)
from medsurvival3d.utils.survival_labels import time_to_survival_bin
from sksurv.metrics import concordance_index_censored as _sksurv_cic

# All survival losses that produce a full survival curve (S(t) at each bin).
# Cox and soft_logrank produce only a scalar risk, not a curve.
CURVE_LOSSES = ("nll", "deephit", "pmf", "mtlr", "bcesurv", "weibull", "pchazard")


def sksurv_cindex(time, event, risk):
    """Harrell C-index via scikit-survival. event=1 -> observed event."""
    import numpy as np
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=float)
    if event.sum() == 0:
        return float("nan")
    return float(_sksurv_cic(event, time, risk)[0])


def sksurv_ibs(y_train, y_test, surv_at_times, times):
    """Integrated Brier score (IPCW) via scikit-survival."""
    from sksurv.metrics import integrated_brier_score
    return float(integrated_brier_score(y_train, y_test, surv_at_times, times))


def _torch_load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _checkpoint_stratification_cutpoint(checkpoint):
    """Return the cutpoint persisted by BaseModel.on_save_checkpoint, or None."""
    saved = checkpoint.get("stratification_cutpoint")
    if saved is None:
        return None
    saved = float(saved)
    if math.isnan(saved):
        return None
    return saved


def _as_path(value):
    return Path(os.path.expanduser(str(value))).resolve()


def _resolve_device(device_cfg):
    if device_cfg is None or str(device_cfg).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device_cfg))


def _load_training_cfg(exp_dir, splits_json, fold):
    if OmegaConf is None:
        raise ModuleNotFoundError("Hydra/OmegaConf is required for survival inference.")
    cfg = OmegaConf.load(exp_dir / "config.yaml")
    cfg.model.pretrained = False
    cfg.model.chpt_path = None
    cfg.data.module.fold = int(fold)
    cfg.data.module.split_file = str(_as_path(splits_json))
    cfg.data.module.test_transforms = None
    if "trainer" in cfg:
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.strategy = "auto"
        cfg.trainer.pop("logger", None)
        cfg.trainer.pop("callbacks", None)
    return cfg


def _fold_dir(exp_dir, fold):
    candidates = [exp_dir / f"fold_{fold}", exp_dir / str(fold)]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


_FOLD_DIR_RE = re.compile(r"^(?:fold_)?(\d+)$")


def discover_folds(exp_dir):
    """Fold indices that have a directory under `exp_dir`, ascending.

    Recognises both layouts `_fold_dir` accepts (`0/` and `fold_0/`). Used when
    `folds` is left unset, so a run infers its own fold count rather than failing
    partway through against a hardcoded [0, 1, 2, 3, 4] — a failure that costs a
    full inference pass per existing fold before it hits the missing one.
    """
    exp_dir = Path(exp_dir)
    if not exp_dir.is_dir():
        return []
    folds = set()
    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = _FOLD_DIR_RE.match(child.name)
        if match:
            folds.add(int(match.group(1)))
    return sorted(folds)


def _checkpoint_score_from_name(path):
    text = str(path)
    patterns = [
        r"(?:Val[/_\- ]?C[-_ ]?index|val[/_\- ]?c[-_ ]?index)[=:_\-]?([0-9]*\.?[0-9]+)",
        r"(?:C[-_ ]?index|c[-_ ]?index)[=:_\-]?([0-9]*\.?[0-9]+)",
    ]
    scores = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            try:
                scores.append(float(match.group(1)))
            except ValueError:
                pass
    return scores[-1] if scores else None


def _checkpoint_score_from_metadata(path):
    checkpoint = _torch_load_checkpoint(path, map_location="cpu")
    callbacks = checkpoint.get("callbacks", {})
    scores = []
    for state in callbacks.values():
        if not isinstance(state, dict):
            continue
        for key, value in state.items():
            if "c-index" not in str(key).lower() and "c_index" not in str(key).lower():
                continue
            if torch.is_tensor(value):
                value = value.detach().cpu().item()
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                scores.append(float(value))
        monitor = str(state.get("monitor", "")).lower()
        value = state.get("best_model_score")
        if ("c-index" in monitor or "c_index" in monitor) and value is not None:
            if torch.is_tensor(value):
                value = value.detach().cpu().item()
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                scores.append(float(value))
    return max(scores) if scores else None


def select_best_checkpoint(exp_dir, fold, checkpoint_glob):
    root = _fold_dir(exp_dir, fold)
    paths = sorted(root.rglob(checkpoint_glob))
    if not paths:
        raise FileNotFoundError(
            f"No checkpoints matching {checkpoint_glob!r} found under {root}"
        )

    scored = []
    missing = []
    for path in paths:
        score = _checkpoint_score_from_name(path)
        if score is None:
            score = _checkpoint_score_from_metadata(path)
        if score is None:
            missing.append(str(path))
        else:
            scored.append((score, path))

    if not scored:
        raise RuntimeError(
            "Could not determine validation C-index for any checkpoint. "
            "Expected a filename such as 'epoch=12-Val_C-index=0.7345.ckpt' "
            "or ModelCheckpoint callback metadata with best_model_score monitored "
            f"on Val/C-index. Checked: {missing}"
        )
    return max(scored, key=lambda item: item[0])


def _bin_columns(labels, num_bins):
    labels = list(labels or [])
    if len(labels) == num_bins:
        return [str(label) for label in labels]
    return [f"bin_{idx}" for idx in range(num_bins)]


def _landmark_indices(landmark_years, upper_bounds, num_bins=None):
    bounds = [None if value is None else float(value) for value in upper_bounds]
    valid = [
        (idx, value)
        for idx, value in enumerate(bounds)
        if value is not None and (num_bins is None or idx < num_bins)
    ]
    result = {}
    for year in landmark_years:
        year = float(year)
        exact = [idx for idx, value in valid if math.isclose(value, year)]
        if exact:
            result[year] = exact[0]
            continue
        earlier = [(idx, value) for idx, value in valid if value < year]
        if earlier:
            result[year] = max(earlier, key=lambda item: item[1])[0]
        elif valid:
            result[year] = min(valid, key=lambda item: abs(item[1] - year))[0]
    return result


def _move_target_to_device(target, device):
    if isinstance(target, dict):
        return {key: value.to(device) for key, value in target.items()}
    return target.to(device)


def _tensor_to_numpy(tensor):
    return tensor.detach().cpu().float().numpy()


def _resolve_survival_loss_name(training_cfg):
    """Read survival_loss.name from a checkpoint's training config, defaulting to 'nll'.

    For a composite loss, resolve to its ``primary`` member, since that member's
    head output is the one that drove training metrics and defines inference.
    """
    cfg = training_cfg.model.get("survival_loss", {"name": "nll"})
    name = str(cfg.get("name", "nll")).lower()
    if name == "composite":
        primary = cfg.get("primary")
        if primary is None:
            raise ValueError("composite survival_loss in checkpoint has no 'primary'.")
        return str(primary).lower()
    return name


def run_split_inference(
    model, dataloader, dataset, device, split, fold, cut_points_years, num_time_bins
):
    outputs = {
        "logits": [],
        "hazard": [],
        "pmf": [],
        "survival": [],
        "survival_time": [],
        "risk": [],
        "p_high": [],
    }
    time_bins = []
    times = []
    events = []
    seen = 0

    model.eval()
    with torch.no_grad():
        for images, target in dataloader:
            images = images.to(device)
            target = _move_target_to_device(target, device)
            y_hat = model(images)
            batch_size = images.shape[0]
            for key in outputs:
                outputs[key].append(_tensor_to_numpy(y_hat[key]))
            # Mirror unpack_survival_targets' precedence: when a continuous time
            # is present it is authoritative and the bin is derived from it.
            # SurvivalData fabricates "time_bin" as int(time_years) whenever the
            # label carried no explicit bin, which exceeds num_time_bins - 1 for
            # any cohort followed past the last cut point (e.g. 10.7y -> 10 on a
            # 5-bin model). Only trust the batch's bin when there is no time.
            if "time" in target:
                batch_time = target["time"].reshape(-1)
                batch_bin = time_to_survival_bin(
                    batch_time, cut_points_years, num_time_bins
                )
            else:
                batch_time = target["time_bin"].reshape(-1)
                batch_bin = batch_time
            time_bins.append(_tensor_to_numpy(batch_bin).reshape(-1))
            times.append(_tensor_to_numpy(batch_time).reshape(-1))
            events.append(_tensor_to_numpy(target["event"]).reshape(-1))
            seen += batch_size

    logits = np.concatenate(outputs["logits"], axis=0)
    hazard = np.concatenate(outputs["hazard"], axis=0)
    pmf = np.concatenate(outputs["pmf"], axis=0)
    survival = np.concatenate(outputs["survival"], axis=0)
    survival_time = np.concatenate(outputs["survival_time"], axis=0).reshape(-1)
    risk_per_sample = np.concatenate(outputs["risk"], axis=0).reshape(-1)
    p_high = np.concatenate(outputs["p_high"], axis=0).reshape(-1)
    patient_ids = list(dataset.img_files[:seen])

    return {
        "patient_id": patient_ids,
        "split": split,
        "fold": fold,
        "time_bin": np.concatenate(time_bins).astype(int),
        "time": np.concatenate(times),
        "event": np.concatenate(events).astype(int),
        "logits": logits,
        "hazards": hazard,
        "pmf": pmf,
        "survival": survival,
        "predicted_survival_time": survival_time,
        # Cox-mode "risk" is the head scalar; NLL/DeepHit fall back to -∑survival.
        "risk_scalar": risk_per_sample,
        "risk": -survival.sum(axis=1),
        "p_high": p_high,
    }


def _mean_se(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def km_survival_at(times, events, horizon):
    """KM survival probability at a single horizon via lifelines."""
    from lifelines import KaplanMeierFitter
    kmf = KaplanMeierFitter().fit(np.asarray(times, float), np.asarray(events).astype(int))
    return float(kmf.predict(float(horizon)))


def km_step_curve(times, events):
    """Return (timeline, survival) arrays of the KM step curve via lifelines."""
    from lifelines import KaplanMeierFitter
    kmf = KaplanMeierFitter().fit(np.asarray(times, float), np.asarray(events).astype(int))
    sf = kmf.survival_function_
    return sf.index.to_numpy(), sf.iloc[:, 0].to_numpy()


def compute_logrank_stat(times, events, group_high):
    """Return (test_statistic, p_value) via lifelines two-group log-rank."""
    from lifelines.statistics import logrank_test
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(int)
    group_high = np.asarray(group_high).astype(bool)
    a, b = group_high, ~group_high
    if a.sum() == 0 or b.sum() == 0 or events.sum() == 0:
        return float("nan"), float("nan")
    res = logrank_test(
        times[a], times[b],
        event_observed_A=events[a], event_observed_B=events[b],
    )
    return float(res.test_statistic), float(res.p_value)


def compute_hazard_ratio(times, events, group_high):
    """HR (high vs low) via a univariate Cox model in lifelines."""
    import pandas as pd
    from lifelines import CoxPHFitter

    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(int)
    group_high = np.asarray(group_high).astype(int)
    if events.sum() == 0 or len(np.unique(group_high)) < 2:
        return float("nan")
    df = pd.DataFrame({"time": times, "event": events, "high": group_high})
    try:
        cph = CoxPHFitter().fit(df, duration_col="time", event_col="event")
        return float(np.exp(cph.params_["high"]))
    except Exception:
        return float("nan")


def write_matrix_csv(path, patient_ids, matrix, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id"] + columns)
        for patient_id, row in zip(patient_ids, matrix):
            writer.writerow([patient_id] + [float(value) for value in row])


def write_predictions(outputs, out_dir, bin_columns, landmark_map, cutoff, survival_loss_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    if survival_loss_name == "soft_logrank":
        header = [
            "patient_id",
            "split",
            "fold",
            "time",
            "time_bin",
            "event",
            "logit",
            "p_high",
            "risk_group",
        ]
        with (out_dir / "predictions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for idx, patient_id in enumerate(outputs["patient_id"]):
                p = float(outputs["p_high"][idx])
                writer.writerow([
                    patient_id,
                    outputs["split"],
                    outputs["fold"],
                    float(outputs["time"][idx]),
                    int(outputs["time_bin"][idx]),
                    int(outputs["event"][idx]),
                    float(outputs["risk"][idx]),  # logit (fc_risk scalar)
                    p,
                    "high" if p >= cutoff else "low",
                ])
        return
    risk_groups = np.where(outputs["risk"] >= cutoff, "high", "low")
    header = [
        "patient_id",
        "split",
        "fold",
        "time",
        "time_bin",
        "event",
        "predicted_survival_time",
        "risk",
        "risk_group",
    ]
    years = sorted(landmark_map)

    has_curve = survival_loss_name in CURVE_LOSSES
    if has_curve:
        header.extend([
            f"pred_risk_{int(year) if year.is_integer() else year:g}y" for year in years
        ])

    with (out_dir / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, patient_id in enumerate(outputs["patient_id"]):
            row = [
                patient_id,
                outputs["split"],
                outputs["fold"],
                float(outputs["time"][idx]),
                int(outputs["time_bin"][idx]),
                int(outputs["event"][idx]),
                (float(outputs["predicted_survival_time"][idx]) if has_curve else float("nan")),
                float(outputs["risk"][idx]),
                risk_groups[idx],
            ]
            if has_curve:
                row.extend([
                    float(1.0 - outputs["survival"][idx, landmark_map[year]]) for year in years
                ])
            writer.writerow(row)

    if survival_loss_name == "nll":
        write_matrix_csv(out_dir / "logits.csv", outputs["patient_id"], outputs["logits"], bin_columns)
        write_matrix_csv(out_dir / "hazards.csv", outputs["patient_id"], outputs["hazards"], bin_columns)
        write_matrix_csv(out_dir / "survival_curves.csv", outputs["patient_id"], outputs["survival"], bin_columns)
    elif survival_loss_name == "deephit":
        # Note: hazard logits (fc_hazard) are not trained under deephit, so we
        # do not persist them. The trained projection is fc_pmf → pmf.csv.
        write_matrix_csv(out_dir / "pmf.csv", outputs["patient_id"], outputs["pmf"], bin_columns)
        write_matrix_csv(out_dir / "survival_curves.csv", outputs["patient_id"], outputs["survival"], bin_columns)
    elif survival_loss_name in CURVE_LOSSES:
        # pmf/mtlr/bcesurv/weibull/pchazard: write the survival curve only.
        # No logits or pmf matrices are trained by these losses.
        write_matrix_csv(out_dir / "survival_curves.csv", outputs["patient_id"], outputs["survival"], bin_columns)
    elif survival_loss_name == "cox":
        # Cox produces only a scalar risk; no curve outputs.
        pass
    # soft_logrank: handled by its own early-return branch above; nothing to do here.


def compute_metrics(outputs, survival_loss_name, train_times=None, train_events=None):
    metrics = {
        "c_index": sksurv_cindex(outputs["time"], outputs["event"], outputs["risk"]),
        "n_patients": len(outputs["patient_id"]),
        "n_events": int(np.sum(outputs["event"])),
    }
    if survival_loss_name in CURVE_LOSSES:
        test_time = np.asarray(outputs["time"], dtype=float)
        test_event = np.asarray(outputs["event"]).astype(bool)
        survival = np.asarray(outputs["survival"])

        from sksurv.util import Surv
        y_test = Surv.from_arrays(test_event, test_time)
        if train_times is not None and train_events is not None:
            y_train = Surv.from_arrays(
                np.asarray(train_events).astype(bool),
                np.asarray(train_times, dtype=float),
            )
        else:
            # Fallback: use test set as its own censoring reference (documented limitation).
            y_train = y_test

        # Valid IBS grid: strictly inside test follow-up, clipped to event range.
        observed_times = test_time[test_event]
        if observed_times.size > 0:
            lo = max(1, int(observed_times.min()) + 1)
        else:
            lo = 1
        hi = int(test_time.max())
        try:
            if lo < hi:
                eval_times = np.arange(lo, hi, dtype=float)
                metrics["ibs"] = sksurv_ibs(y_train, y_test, survival[:, eval_times.astype(int)], eval_times)
            else:
                metrics["ibs"] = float("nan")
        except (ValueError, IndexError):
            metrics["ibs"] = float("nan")
    else:
        metrics["ibs"] = float("nan")

    if survival_loss_name == "soft_logrank":
        group_high = outputs["p_high"] >= 0.5
        chi2, p_value = compute_logrank_stat(outputs["time"], outputs["event"], group_high)
        hr = compute_hazard_ratio(outputs["time"], outputs["event"], group_high)
        metrics["logrank_chi2"] = chi2
        metrics["logrank_p"] = p_value
        metrics["hazard_ratio"] = hr
        metrics["fraction_high"] = float(group_high.mean())
    return metrics


def plot_km_high_low(outputs, cutoff, path, score_key="risk"):
    path.parent.mkdir(parents=True, exist_ok=True)
    score = outputs[score_key]
    high = score >= cutoff
    plt.figure(figsize=(6, 4))
    for label, mask, color in [
        ("Low risk", ~high, "#1f77b4"),
        ("High risk", high, "#d62728"),
    ]:
        if np.sum(mask) == 0:
            continue
        x, y = km_step_curve(outputs["time"][mask], outputs["event"][mask])
        plt.step(x, y, where="post", label=f"{label} (n={np.sum(mask)})", color=color)
    plt.xlabel("Time (years)")
    plt.ylabel("Kaplan-Meier survival")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def landmark_rows(outputs, landmark_map, cutoff):
    rows = []
    masks = {
        "all": np.ones(len(outputs["patient_id"]), dtype=bool),
        "low": outputs["risk"] < cutoff,
        "high": outputs["risk"] >= cutoff,
    }
    for group, mask in masks.items():
        for year, idx in sorted(landmark_map.items()):
            pred_risk = 1.0 - outputs["survival"][mask, idx]
            pred_mean, pred_se = _mean_se(pred_risk)
            km_survival = km_survival_at(
                outputs["time"][mask],
                outputs["event"][mask],
                year,
            )
            rows.append(
                {
                    "group": group,
                    "year": int(year) if float(year).is_integer() else year,
                    "predicted_mean_risk": pred_mean,
                    "predicted_se": pred_se,
                    "km_risk": float(1.0 - km_survival) if not math.isnan(km_survival) else float("nan"),
                    "n_patients": int(np.sum(mask)),
                    "n_events": int(np.sum(outputs["event"][mask])),
                }
            )
    return rows


def write_landmark_risks(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "group",
        "year",
        "predicted_mean_risk",
        "predicted_se",
        "km_risk",
        "n_patients",
        "n_events",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def plot_landmark_bars(rows, path):
    plot_rows = [row for row in rows if row["group"] == "all"]
    years = [str(row["year"]) for row in plot_rows]
    x = np.arange(len(years))
    width = 0.35
    pred = [row["predicted_mean_risk"] for row in plot_rows]
    pred_se = [row["predicted_se"] for row in plot_rows]
    km = [row["km_risk"] for row in plot_rows]

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.bar(x - width / 2, pred, width, yerr=pred_se, label="Predicted", color="#4c78a8", capsize=4)
    plt.bar(x + width / 2, km, width, label="KM actual", color="#f58518", capsize=4)
    plt.xticks(x, [f"{year}y" for year in years])
    plt.ylabel("Cumulative recurrence risk")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def load_model(training_cfg, checkpoint_path, device):
    if instantiate is None:
        raise ModuleNotFoundError("Hydra is required to instantiate the survival model.")
    model = instantiate(training_cfg.model)
    checkpoint = _torch_load_checkpoint(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def prediction_dataloader(datamodule, dataset):
    num_workers = int(getattr(datamodule, "num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=datamodule.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _reuse_outputs_for_split(source_outputs, split):
    """Copy a completed inference pass so it can be written under another split.

    run_split_inference stamps the producing split into its result (see the
    "split" key it returns), so a reused pass must be relabelled or the rows land
    in the test CSV tagged "val". Copies rather than aliases because the caller
    rewrites "risk" in place.
    """
    reused = dict(source_outputs)
    reused["split"] = split
    return reused


def _splits_are_identical(left, right):
    """True when two datasets hold the same case ids in the same order.

    Order matters: prediction rows are written positionally, so a reordered list
    would silently misalign labels even though the patient set matches.
    """
    left_ids = getattr(left, "img_files", None)
    right_ids = getattr(right, "img_files", None)
    if left_ids is None or right_ids is None:
        return False
    return list(left_ids) == list(right_ids)


def run_fold(cfg, exp_dir, pred_dir, fold, device, metrics_rows, pooled_val_risks):
    if instantiate is None:
        raise ModuleNotFoundError("Hydra is required to instantiate the survival data module.")
    score, checkpoint_path = select_best_checkpoint(exp_dir, fold, cfg.checkpoint_glob)
    training_cfg = _load_training_cfg(exp_dir, cfg.splits_json, fold)
    model, checkpoint = load_model(training_cfg, checkpoint_path, device)
    saved_cutpoint = _checkpoint_stratification_cutpoint(checkpoint)
    datamodule = instantiate(training_cfg.data).module
    datamodule.setup("predict")

    num_bins = int(training_cfg.model.num_time_bins)
    cut_points_years = torch.as_tensor(
        list(training_cfg.model.survival_cut_points_years), dtype=torch.float32
    )
    survival_loss_name = _resolve_survival_loss_name(training_cfg)
    bin_columns = _bin_columns(cfg.time_bin_labels, num_bins)
    landmark_map = _landmark_indices(
        cfg.landmark_years,
        cfg.time_bin_upper_bounds_years,
        num_bins=num_bins,
    )

    # Extract training labels for IPCW metrics (censoring distribution).
    train_times = None
    train_events = None
    if survival_loss_name in CURVE_LOSSES:
        train_ds = datamodule.train_dataset
        _tr_times = []
        _tr_events = []
        for case_id in train_ds.img_files:
            label = train_ds.labels[case_id]
            if isinstance(label, dict):
                ev = label["event"]
                if "time" in label:
                    t = label["time"]
                elif "time_years" in label:
                    t = label["time_years"]
                elif "time_months" in label:
                    t = float(label["time_months"]) / 12.0
                else:
                    t = label.get("time_bin", 0)
                    warnings.warn(
                        f"Label for case '{case_id}' has no continuous time key "
                        "(time / time_years / time_months); falling back to 'time_bin' "
                        "as a continuous survival time.  Using a discretised bin index "
                        "as continuous time may bias IPCW censoring weights.",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                t, ev = label
            _tr_times.append(float(t))
            _tr_events.append(bool(ev))
        train_times = np.asarray(_tr_times, dtype=float)
        train_events = np.asarray(_tr_events, dtype=bool)

    fold_outputs = {}
    # _load_split_ids aliases 'test' to this fold's held-out 'val' set (see
    # data/survival.py:25), so the two passes are usually identical work. Run the
    # model once and reuse it, while still writing both output sets unchanged.
    reuse_val_for_test = _splits_are_identical(
        datamodule.val_dataset, datamodule.test_dataset
    )
    for split, dataloader, dataset in [
        ("val", prediction_dataloader(datamodule, datamodule.val_dataset), datamodule.val_dataset),
        ("test", prediction_dataloader(datamodule, datamodule.test_dataset), datamodule.test_dataset),
    ]:
        if split == "test" and reuse_val_for_test:
            outputs = _reuse_outputs_for_split(fold_outputs["val_outputs"], split)
        else:
            outputs = run_split_inference(
                model, dataloader, dataset, device, split, fold, cut_points_years, num_bins
            )
        if survival_loss_name in ("cox", "soft_logrank"):
            outputs["risk"] = outputs["risk_scalar"]
        if split == "val":
            if survival_loss_name == "soft_logrank":
                if saved_cutpoint is not None:
                    cutoff = saved_cutpoint
                    cutoff_source = "checkpoint_max_logrank_cutpoint"
                else:
                    cutoff = 0.5
                    cutoff_source = "fixed_0.5_p_high"
            else:
                cutoff = float(np.median(outputs["risk"]))
                cutoff_source = "fold_val_median"
            pooled_val_risks.extend(outputs["risk"].tolist())
            cutoff_path = pred_dir / f"fold_{fold}" / "risk_cutoff.json"
            cutoff_path.parent.mkdir(parents=True, exist_ok=True)
            cutoff_path.write_text(json.dumps({"cutoff": cutoff}, indent=2))
        else:
            cutoff = fold_outputs["val_cutoff"]
            cutoff_source = fold_outputs["val_cutoff_source"]

        out_dir = pred_dir / f"fold_{fold}" / split
        write_predictions(outputs, out_dir, bin_columns, landmark_map, cutoff, survival_loss_name)
        score_key = "p_high" if survival_loss_name == "soft_logrank" else "risk"
        plot_km_high_low(outputs, cutoff, out_dir / "km_high_low.png", score_key=score_key)
        if survival_loss_name not in ("cox", "soft_logrank"):
            lmk_rows = landmark_rows(outputs, landmark_map, cutoff)
            write_landmark_risks(lmk_rows, out_dir / "landmark_risks.csv")
            plot_landmark_bars(lmk_rows, out_dir / "landmark_risk_bars.png")

        metrics = compute_metrics(outputs, survival_loss_name, train_times=train_times, train_events=train_events)
        row = {
            "scope": "fold",
            "fold": fold,
            "split": split,
            "c_index": metrics["c_index"],
            "ibs": metrics["ibs"],
            "n_patients": metrics["n_patients"],
            "n_events": metrics["n_events"],
            "cutoff_source": cutoff_source,
            "cutoff": cutoff,
        }
        if survival_loss_name == "soft_logrank":
            row.update({
                "logrank_chi2": metrics["logrank_chi2"],
                "logrank_p": metrics["logrank_p"],
                "hazard_ratio": metrics["hazard_ratio"],
                "fraction_high": metrics["fraction_high"],
            })
        metrics_rows.append(row)
        fold_outputs[f"{split}_outputs"] = outputs
        if split == "val":
            fold_outputs["val_cutoff"] = cutoff
            fold_outputs["val_cutoff_source"] = cutoff_source

    return {
        "fold": fold,
        "checkpoint_path": checkpoint_path,
        "checkpoint_val_c_index": score,
        "training_cfg": training_cfg,
        "bin_columns": bin_columns,
        "landmark_map": landmark_map,
        **fold_outputs,
    }


def make_ensemble_outputs(fold_results, survival_loss_name):
    """Pool per-fold held-out predictions into one full-cohort out-of-fold table.

    Every fold predicts on its own held-out set and those sets are disjoint, so their
    union is the whole cohort with each patient scored exactly once, by the one model
    that did not train on them. Rows are therefore CONCATENATED along the patient axis.

    This previously averaged across folds with `np.stack(...).mean(axis=0)`, which is
    only valid if every fold scored the same patients. That does not hold: with unequal
    fold sizes np.stack raises outright, and with equal ones it silently averages
    different patients together.

    Each per-loss derivation below is row-wise, so pooling first and deriving after is
    equivalent to deriving per fold and pooling after.
    """

    def pooled(field):
        return np.concatenate(
            [result["test_outputs"][field] for result in fold_results], axis=0
        )

    meta = {
        # patient_id is a list of case ids, not an array
        "patient_id": [
            pid for result in fold_results for pid in result["test_outputs"]["patient_id"]
        ],
        # Not a held-out test set: this is the pooled out-of-fold table, the union of
        # every fold's held-out set, i.e. the full training cohort with each patient
        # scored once by the one model that did not train on them. Labelling it
        # "test" invites reporting it as held-out performance. Sibling file
        # oof_validation_cutoff.json already uses this vocabulary.
        "split": "oof",
        "fold": "ensemble",
        "time_bin": pooled("time_bin"),
        "time": pooled("time"),
        "event": pooled("event"),
    }

    if survival_loss_name == "soft_logrank":
        logit = pooled("risk")
        return {
            **meta,
            "p_high": 1.0 / (1.0 + np.exp(-logit)),
            "risk": logit,
            "predicted_survival_time": np.full_like(logit, fill_value=np.nan, dtype=float),
        }

    if survival_loss_name == "cox":
        risk = pooled("risk")
        return {
            **meta,
            "risk": risk,
            "predicted_survival_time": np.full_like(risk, fill_value=np.nan, dtype=float),
        }

    if survival_loss_name == "deephit":
        pmf = pooled("pmf")
        survival = (1.0 - np.cumsum(pmf, axis=1)).clip(0.0, 1.0)
        survival_time = _tensor_to_numpy(survival_to_time(torch.as_tensor(survival))).reshape(-1)
        return {
            **meta,
            "pmf": pmf,
            "survival": survival,
            "predicted_survival_time": survival_time,
            "risk": -survival.sum(axis=1),
        }

    if survival_loss_name in CURVE_LOSSES and survival_loss_name != "nll":
        # pmf/mtlr/bcesurv/weibull/pchazard: already-correct survival curves.
        survival = pooled("survival")
        survival_time = _tensor_to_numpy(survival_to_time(torch.as_tensor(survival))).reshape(-1)
        return {
            **meta,
            "survival": survival,
            "predicted_survival_time": survival_time,
            "risk": -survival.sum(axis=1),
        }

    # nll (default)
    logits = pooled("logits")
    hazards = _tensor_to_numpy(logits_to_hazard(torch.as_tensor(logits)))
    survival = _tensor_to_numpy(hazard_to_survival(torch.as_tensor(hazards)))
    survival_time = _tensor_to_numpy(survival_to_time(torch.as_tensor(survival))).reshape(-1)
    return {
        **meta,
        "logits": logits,
        "hazards": hazards,
        "survival": survival,
        "predicted_survival_time": survival_time,
        "risk": -survival.sum(axis=1),
    }


def write_metrics_csv(metrics_rows, path):
    header = [
        "scope",
        "fold",
        "split",
        "c_index",
        "ibs",
        "n_patients",
        "n_events",
        "cutoff_source",
        "cutoff",
        "logrank_chi2",
        "logrank_p",
        "hazard_ratio",
        "fraction_high",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow({k: row.get(k, "") for k in header})


def _inference_impl(cfg):
    exp_dir = _as_path(cfg.exp_dir)
    pred_dir = _as_path(cfg.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)

    folds = list(cfg.folds) if cfg.folds is not None else discover_folds(exp_dir)
    if not folds:
        raise FileNotFoundError(
            f"No fold directories (`0/` or `fold_0/`) found under {exp_dir}. "
            "exp_dir must be the run-id directory holding config.yaml next to the "
            "numbered fold directories. Pass folds=[...] to override discovery."
        )

    metrics_rows = []
    pooled_val_risks = []
    fold_results = []
    for fold in folds:
        fold_results.append(
            run_fold(
                cfg=cfg,
                exp_dir=exp_dir,
                pred_dir=pred_dir,
                fold=int(fold),
                device=device,
                metrics_rows=metrics_rows,
                pooled_val_risks=pooled_val_risks,
            )
        )

    if len(fold_results) > 1:
        survival_loss_name = _resolve_survival_loss_name(fold_results[0]["training_cfg"])

        if survival_loss_name == "soft_logrank":
            pooled_cutoff = 0.5
            cutoff_source = "fixed_0.5_p_high"
        else:
            pooled_cutoff = float(np.median(np.asarray(pooled_val_risks, dtype=float)))
            cutoff_source = "pooled_oof_validation_median"
        cutoff_path = pred_dir / "ensemble" / "oof_validation_cutoff.json"
        cutoff_path.parent.mkdir(parents=True, exist_ok=True)
        cutoff_path.write_text(json.dumps({"pooled_oof_cutoff": pooled_cutoff}, indent=2))

        ensemble = make_ensemble_outputs(fold_results, survival_loss_name)
        out_dir = pred_dir / "ensemble" / "test"
        write_predictions(
            ensemble,
            out_dir,
            fold_results[0]["bin_columns"],
            fold_results[0]["landmark_map"],
            pooled_cutoff,
            survival_loss_name,
        )
        score_key = "p_high" if survival_loss_name == "soft_logrank" else "risk"
        plot_km_high_low(
            ensemble, pooled_cutoff, out_dir / "km_high_low.png", score_key=score_key
        )
        if survival_loss_name not in ("cox", "soft_logrank"):
            lmk_rows = landmark_rows(ensemble, fold_results[0]["landmark_map"], pooled_cutoff)
            write_landmark_risks(lmk_rows, out_dir / "landmark_risks.csv")
            plot_landmark_bars(lmk_rows, out_dir / "landmark_risk_bars.png")
        # The pooled ensemble's test set is the union of all fold test sets (≈ the full
        # cohort), so no separate training cohort is passed here.  compute_metrics will
        # fall back to y_train = y_test, meaning IPCW censoring weights are estimated
        # from the pooled cohort itself.  This is intentional: we have the full cohort
        # available, so it is the natural reference population, not a bug or limitation.
        metrics = compute_metrics(ensemble, survival_loss_name)
        ensemble_row = {
            "scope": "ensemble",
            "fold": "all",
            "split": "oof",  # see make_ensemble_outputs
            "c_index": metrics["c_index"],
            "ibs": metrics["ibs"],
            "n_patients": metrics["n_patients"],
            "n_events": metrics["n_events"],
            "cutoff_source": cutoff_source,
            "cutoff": pooled_cutoff,
        }
        if survival_loss_name == "soft_logrank":
            ensemble_row.update({
                "logrank_chi2": metrics["logrank_chi2"],
                "logrank_p": metrics["logrank_p"],
                "hazard_ratio": metrics["hazard_ratio"],
                "fraction_high": metrics["fraction_high"],
            })
        metrics_rows.append(ensemble_row)

    write_metrics_csv(metrics_rows, pred_dir / "metrics.csv")


if hydra is not None:
    inference = hydra.main(
        version_base=None,
        config_path="../cli_configs",
        config_name="inference_survival",
    )(_inference_impl)
else:
    def inference(_cfg=None):
        raise ModuleNotFoundError("Hydra/OmegaConf is required for survival inference.")


def main():
    if make_omegaconf_resolvers is not None:
        make_omegaconf_resolvers()
    inference()


if __name__ == "__main__":
    main()
