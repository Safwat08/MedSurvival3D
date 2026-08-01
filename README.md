# SSL3D Survival

Fine-tune a self-supervised 3D medical-imaging backbone on time-to-event data.
Fork of the [Helmholtz Imaging image classification
framework](https://github.com/MIC-DKFZ/image_classification), retargeted from
classification to survival, and able to start from
[nnssl](https://github.com/MIC-DKFZ/nnssl) checkpoints.

Two Hydra-driven commands: **`medsurvival3d-train`** and **`medsurvival3d-infer`**.

> 📖 Bringing your own raw NIfTI cohort? Follow the
> **[step-by-step tutorial](docs/tutorials/3d-mri-survival.md)** instead — it covers
> staging, preprocessing, labels, training, and inference end to end.

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its license.</sub>

## Quickstart with Docker

Needs an NVIDIA driver on the host and nothing else.

```shell
docker build -t medsurvival3d:latest .     # ~10 min
mkdir -p ~/ms3d/ckpt ~/ms3d/exp            # make these first, or Docker creates them root-owned
```

```shell
docker run --rm --gpus all --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  -v ~/ms3d/ckpt:/ckpt \
  -v ~/ms3d/exp:/exp \
  -v /path/to/your/data:/data \
  medsurvival3d:latest \
  medsurvival3d-train env=local data=survival \
    data_dir=/data exp_dir=/exp \
    data.module.image_dir=images_b2nd \
    model.chpt_path=/ckpt/checkpoint_final.pth
```

The S3D backbone (852 MB, CC-BY-4.0) downloads itself into `/ckpt` on the first
run and is checksum-verified. Mount your own copy there to skip the download.
`WANDB_MODE=offline` is already baked into the image.

`--shm-size` and `--user` aren't optional: Docker's default 64 MB `/dev/shm`
crashes the DataLoader workers, and without `--user` everything written to `/exp`
ends up owned by root.

## Or install locally

```shell
pip install -r requirements.txt
pip install -e .        # provides medsurvival3d-train / medsurvival3d-infer
```

Adapt the CUDA version of `torch`/`torchvision` to your driver. The editable
install puts both the package and its configs on the path, so the commands work
from any directory.

## Data

Training reads preprocessed Blosc2 volumes, not NIfTI:

```
<data_dir>/survival_dataset/
├── images_b2nd/<case_id>.b2nd    # one file per case, shape [C, X, Y, Z]
├── survival_labels.json          # {"case_0001": {"event": 1, "time": 2.23}, ...}
└── splits.json                   # [{"train": [...], "val": [...]}, ...] — one entry per fold
```

`event` is 1 for an observed event and 0 for censored. `time` is continuous
follow-up in years (`time_years` and `time_months` work too) — give the raw time
and let the model bin it against `fixed_survival_time_bins.cut_points_years`.

The image directory can be called anything — it's the `data.module.image_dir` key,
which ships as `nnUNetResEncUNetLPlans_3d_fullres`, hence the override above.

The repo will preprocess raw NIfTI into this layout for you; the
[tutorial](docs/tutorials/3d-mri-survival.md) walks through it.

Two things worth getting right up front: `data.cv.k` must equal the number of
folds in `splits.json`, and the case ids must match exactly across the `.b2nd`
filenames, the label keys, and the split lists.

## Configuration

Three config groups compose the run, all shipped under
`src/medsurvival3d/cli_configs/`. Override anything on the command line.

| Group | Default | Sets |
|-------|---------|------|
| `env=` | `local` | `exp_dir`, `data_dir` |
| `model=` | `resenc_survival` | ResEnc backbone + survival head |
| `data=` | `survival` | datamodule, patch size, time bins, and the loss |

`data=survival` is the config wired to `SurvivalDataModule` and the layout above,
so the quickstart passes it only for clarity.

A few overrides that come up often:

- `data.cv.k=<n>` sets the fold count; `data.module.fold=<k>` runs one fold.
- `+trainer.fast_dev_run=true` pushes one train and one val batch through the
  whole graph. Always worth doing before a real run.
- `model.pretrained=False` trains from scratch. Otherwise `model.chpt_path` is
  required, and the run exits with a message if it's missing.
- **Don't set `seed=`.** A fixed seed turns on `deterministic=True`, and the CUDA
  `avg_pool3d` backward has no deterministic kernel, so the run crashes.

## Losses

Ten, chosen by `model.survival_loss.name`:

| | |
|---|---|
| Discrete-time hazard / PMF | `nll`, `pmf`, `mtlr`, `bcesurv`, `pchazard`, `deephit` |
| Continuous-time | `cox` (proportional hazards), `weibull` (parametric AFT) |
| Ranking / stratification | `soft_logrank` (differentiable log-rank) |
| Combination | `composite` — weighted sum, one member marked `primary` |

Each has a `cli_configs/data/survival_<loss>.yaml`. Those are loss-sweep configs
on a different datamodule and they set `save_top_k: 0`, so don't train with them
directly — copy the `model.survival_loss` block out of one into your own config.

## Inference

```shell
medsurvival3d-infer \
  exp_dir=<run-id dir> \
  splits_json=/path/to/splits.json \
  pred_dir=/your/predictions/out
```

Inference's `exp_dir` is **not** the `exp_dir=` you passed to training. Training
nests output under a run id, and inference wants that innermost directory — the
one holding `config.yaml` next to the numbered fold directories:

```
<training exp_dir>/debug/survival/<name>/checkpoints/<uuid>/
├── config.yaml          <- point inference HERE
├── 0/epoch=00-Val_C-index=0.8276.ckpt
├── 1/...
└── 2/...
```

It runs whichever fold directories it finds under `exp_dir`, so there's nothing to
pass for the usual case. Add `folds=[0,2]` to restrict it to a subset.

You get `predictions.csv`, survival curves, KM plots and landmark risk tables per
fold, plus a pooled `metrics.csv` (C-index, IBS, event counts). With more than one
fold you also get `ensemble/`: since each fold predicts only on its own held-out
cases, that table is their concatenation — the full cohort, each patient scored
once by the model that didn't train on them. It's cross-validated, not held-out,
which is why its rows are labelled `split=oof`.

`cox` and `soft_logrank` produce a scalar risk only, so they get no survival
curve, no IBS, and no landmark table.

---

**If you use this codebase, please cite:**
```
   @misc{Openmind,
   title={An OpenMind for 3D medical vision self-supervised learning},
   author={Tassilo Wald and Constantin Ulrich and Jonathan Suprijadi and Sebastian Ziegler and Michal Nohel and Robin Peretzke and Gregor Köhler and Klaus H. Maier-Hein},
   year={2025},
   eprint={2412.17041},
   archivePrefix={arXiv},
   primaryClass={cs.CV},
   url={https://arxiv.org/abs/2412.17041},
   }
```
