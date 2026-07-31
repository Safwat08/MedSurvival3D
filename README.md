# SSL3D Survival

This repository is a fork of the original 3D medical image classification codebase
from the [Helmholtz Imaging image classification framework](https://github.com/MIC-DKFZ/image_classification).
It has been adapted for 3D survival modeling and can fine-tune checkpoints from
[nnssl](https://github.com/MIC-DKFZ/nnssl).

<sub>Copyright German Cancer Research Center (DKFZ) and contributors. Please make sure that your usage of this code is in compliance with its license.</sub>

## Installation

Install into a virtual environment. `requirements.txt` carries the full
dependency set; the editable install then puts the package and its two console
commands on your `PATH`:

```shell
pip install -r requirements.txt
pip install -e .          # provides the `medsurvival3d-train` / `medsurvival3d-infer` commands
```

You may need to adapt the CUDA versions for `torch` and `torchvision`.

## Running 3D Survival

> This fork trains **discrete-time survival** models, not the upstream
> classification task. After `pip install -e .` two Hydra-driven console
> commands are on your `PATH`: `medsurvival3d-train` (training) and
> `medsurvival3d-infer` (inference). The editable install makes package imports
> and Hydra config discovery resolve from **any** working directory — you no
> longer need to `cd` into the repo.

`medsurvival3d-train` composes environment, model, and data config groups
(shipped as package data under `src/medsurvival3d/cli_configs/`). Override any
value on the command line:

| Group | Options | Default |
|-------|---------|---------|
| `env=` | environment config name | project default |
| `model=` | model config name | project default |
| `data=` | dataset/loss config name | project default |

The `data=` choice selects **both the dataset and the survival loss** (e.g.
NLL/logistic-hazard, Cox, DeepHit, PMF, MTLR, BCE survival, Weibull, PC-Hazard,
composite, or soft-logrank).

## Data preparation

Training does not read NIfTI. It reads one channel-stacked Blosc2 volume per
case, plus a splits file and a labels file. Stage your raw data like nnU-Net:

```
<raw>/imagesTr/<case_id>_0000.nii.gz    # one file per modality: _0000, _0001, ...
<raw>/masks/<case_id>_0000_bet.nii.gz   # optional, see below
```

Then preprocess:

```python
from medsurvival3d.data.preprocessing.datasets.template_brain_preprocessing import (
    load_crop_brainextract_normalize_images,
)

load_crop_brainextract_normalize_images(
    in_folder="<raw>",
    out_folder="<prep>",
    target_spacing=[1.0, 1.0, 1.0],
    patch_size=[96, 96, 96],
    brain_extract=False,
    num_workers=8,
    n_splits=3,
)
```

That writes `<prep>/<case_id>.b2nd` (shape `[C, *patch_size]`) and
`<prep>/splits.json`. You supply `survival_labels.json` yourself, keyed by case id:

```json
{
  "case_0001": {"event": 1, "time": 2.23},
  "case_0002": {"event": 0, "time": 8.67}
}
```

`event` is 1 for an observed event and 0 for censored; `time` is follow-up in
years (`time_years` and `time_months` also work). Give the **continuous** time and
let the model bin it — bin edges come from `fixed_survival_time_bins.cut_points_years`
in the data config, and both training and inference derive bins from `time`.

Point the datamodule at these in your data config:

```yaml
data:
  module:
    data_root_dir: <root>
    image_dir: <prep-relative-to-root>
    label_file: <root>/survival_labels.json
    split_file: <prep>/splits.json
```

### Gotchas

- **`n_splits` must equal `data.cv.k`.** They are set in two different places and
  nothing checks that they agree.
- **The `masks/` slot expects a brain-extraction mask**, and with
  `brain_extract=True` the image is multiplied by it. If you pass a *lesion* mask
  instead, use `brain_extract=False` — the mask then only supplies the crop
  centre, giving a lesion-centred crop of the intact volume. With `True` you
  would zero out everything except the lesion.
- **With no `masks/` directory** the whole volume is resampled down to
  `patch_size`, which distorts anatomy. Prefer supplying a mask.
- **File extension:** the filename patterns hardcode `.nii.gz`, but the reader
  detects gzip from the file contents, not the name. A symlink named `.nii.gz`
  pointing at an uncompressed `.nii` works, so there is no need to recompress a
  large uncompressed dataset.
- **Splits are not stratified on event status.** With few events, a fold can end
  up with too few to compute a meaningful C-index.
- **Site-specific data configs are gitignored** (`survival_synth_*.yaml`,
  `survival_meningioma_*.yaml`) because they hardcode absolute paths. They must
  still live in `src/medsurvival3d/cli_configs/data/` for Hydra's `data=` selector
  to find them, and a fresh clone will not recreate them.

## Train — fine-tune from an SSL checkpoint

The model config defaults to `pretrained: True`, so you **must** pass
`model.chpt_path` or the run crashes in `torch.load(None)`:

```shell
WANDB_MODE=offline medsurvival3d-train \
  env=<env_config> \
  data=<data_config> \
  model.chpt_path=/path/to/checkpoint_final.pth \
  exp_dir=/your/writable/output/dir
```

## Train — from scratch (no checkpoint)

```shell
WANDB_MODE=offline medsurvival3d-train \
  env=<env_config> \
  data=<data_config> \
  model.pretrained=False \
  exp_dir=/your/writable/output/dir
```

## Quick smoke test (one train + val step)

```shell
WANDB_MODE=offline medsurvival3d-train \
  env=<env_config> \
  data=<data_config> \
  model.chpt_path=/path/to/checkpoint_final.pth \
  exp_dir=/your/writable/output/dir \
  data.cv.k=1 +trainer.fast_dev_run=true
```

### Overrides & gotchas

- **`exp_dir=`** — override it with a writable directory for checkpoints and
  W&B logs.
- **Progress bar** — disable it for non-interactive SSH runs with
  `trainer.enable_progress_bar=false trainer.callbacks.progressbar=null`.
- **Do not set `seed=`** — leave the default (`False`). A fixed seed enables
  `deterministic=True`, which crashes the non-deterministic CUDA `avg_pool3d` backward.
- **`WANDB_MODE=offline`** (or `trainer.logger.offline=true`) avoids a W&B login.
- **Cross-validation:** `data.cv.k=<folds>` controls the number of folds.
  `data.module.fold=<k>` picks a specific fold.
- Mixed precision (`trainer.precision='16-mixed'`) is the default.

## Inference / evaluation

The second console command, `medsurvival3d-infer`
(`medsurvival3d/inference/survival.py`), loads the best checkpoint per fold from
a finished run's `exp_dir`, runs val+test, ensembles folds, and writes
`metrics.csv` + per-fold predictions. Required args: `exp_dir`, `splits_json`,
`pred_dir`.

Note that inference's `exp_dir` is **not** the `exp_dir=` you passed to training.
Training nests its output under a run-id, and inference wants that innermost
directory — the one holding `config.yaml` next to the numbered fold dirs:

```
<training exp_dir>/debug/survival/<run name>/checkpoints/<uuid>/
├── config.yaml     <- inference exp_dir points HERE
├── 0/epoch=00-Val_C-index=0.8276.ckpt
├── 1/...
└── 2/...
```

```shell
medsurvival3d-infer \
  exp_dir=.../checkpoints/<uuid> \
  splits_json=/path/to/splits.json \
  pred_dir=/your/predictions/out \
  folds=[0,1,2]
```

Set `folds` to the folds you actually trained; it defaults to `[0,1,2,3,4]` and
will fail on a missing fold directory.

Each fold predicts on its own held-out set, and because those sets are disjoint
the `ensemble/` output is their **concatenation** — the full cohort, each patient
scored once by the one model that did not train on them. It is not an average
across folds.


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

