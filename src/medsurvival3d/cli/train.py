from pathlib import Path
import os
import sys

import hydra
import wandb
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
import torch

from medsurvival3d.cli._resolvers import make_omegaconf_resolvers


def _resolve_fold_loggers(cfg_trainer):
    """Read the logger configuration without mutating `cfg_trainer`.

    Returns `(csv_logger_dir_or_None, wandb_logger_cfg_or_None, trainer_cfg)`, where
    `trainer_cfg` is a copy with both logger keys removed, ready to instantiate.

    The previous inline version deleted `csv_logger_dir` and popped `logger` off the
    live config *inside* the per-fold loop, so fold 1 onwards saw neither key and
    silently lost the wandb logger. Reading without mutating makes the result
    identical for every fold.
    """
    csv_logger_dir = cfg_trainer.get("csv_logger_dir", None)
    logger_cfg = cfg_trainer.get("logger", None)
    trainer_cfg = OmegaConf.create(
        {
            key: value
            for key, value in cfg_trainer.items()
            if key not in ("csv_logger_dir", "logger")
        }
    )
    return csv_logger_dir, logger_cfg, trainer_cfg


@hydra.main(version_base=None, config_path="../cli_configs", config_name="train")
def _train(cfg):

    # seeding
    if cfg.seed:
        # Seed RNG for reproducibility, but do NOT force trainer.deterministic=True:
        # the CUDA avg_pool3d backward has no deterministic kernel and would crash.
        seed_everything(cfg.seed)

    # setup logger
    try:
        Path(
            "./main.log"
        ).unlink()  # gets automatically created, however logs are available in Weights and Biases so we do not need to log twice
    except:
        pass
    log_path = Path(cfg.trainer.logger.save_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Use the path Hydra actually resolved, NOT cfg.output_subdir. Both end in
    # ${make_group_name:} -> uuid4(), and OmegaConf caches resolvers per config
    # object, so re-resolving from the task tree yields a DIFFERENT uuid than the
    # one Hydra used to write config.yaml. See _resolvers.py.
    run_dir = HydraConfig.get().output_subdir
    uid = run_dir.split("/")[-1]
    cfg.trainer.logger.group = uid
    base_logger_name = cfg.trainer.logger.get("name", None)

    # add sync_batchnorm if multiple GPUs are used
    if cfg.trainer.devices > 1 and cfg.trainer.accelerator == "gpu":
        cfg.trainer.sync_batchnorm = True

    # remove callbacks that are not enabled
    cfg.trainer.callbacks = [i for i in cfg.trainer.callbacks.values() if i]
    if not cfg.trainer["enable_checkpointing"]:
        cfg.trainer.callbacks = [
            i
            for i in cfg.trainer.callbacks
            if i["_target_"] != "lightning.pytorch.callbacks.ModelCheckpoint"
        ]

    print(OmegaConf.to_yaml(cfg))

    # Non-interactive terminals (SSH/CI) crash the Rich progress bar (IndexError on
    # clear_live). Disable it automatically when stdout is not a TTY. `callbacks` was
    # flattened to a list above, so drop the RichProgressBar entry by target (Lightning
    # errors if enable_progress_bar=False but a progress-bar callback remains).
    if not sys.stdout.isatty():
        cfg.trainer.enable_progress_bar = False
        cfg.trainer.callbacks = [
            i
            for i in cfg.trainer.callbacks
            if i["_target_"] != "lightning.pytorch.callbacks.RichProgressBar"
        ]

    # Fail fast with a clear message instead of torch.load(None) deep in model build.
    if cfg.model.pretrained and not cfg.model.get("chpt_path"):
        sys.exit(
            "error: model.pretrained=True requires model.chpt_path=/path/to/checkpoint.pth\n"
            "       (or pass model.pretrained=False to train from scratch)"
        )

    # in case of Cross Validation loop over the folds (default is 1 (no Cross Validation))
    for k in range(cfg.data.cv.k):
        if cfg.data.cv.k > 1:
            cfg.data.module.fold = k
        else:
            if cfg.data.module.fold is not None:
                pass
            else:
                # int, not str: splits files are JSON lists indexed by fold, and
                # `splits_data["0"]` raises TypeError.
                cfg.data.module.fold = 0

        if base_logger_name:
            cfg.trainer.logger.name = f"{base_logger_name}_fold_{cfg.data.module.fold}"

        if cfg.trainer["enable_checkpointing"]:
            for i in cfg.trainer.callbacks:
                if i["_target_"] == "lightning.pytorch.callbacks.ModelCheckpoint":
                    # `run_dir` is Hydra's own resolved output_subdir, so checkpoints
                    # land beside the config.yaml Hydra wrote there. Do NOT substitute
                    # cfg.output_subdir: it re-resolves ${make_group_name:} against a
                    # different config object and yields a sibling uuid directory.
                    # medsurvival3d-infer needs both under one exp_dir.
                    i["dirpath"] = os.path.join(
                        run_dir,
                        str(cfg.data.module.fold),
                    )

        # instantiate trainer, model and dataset
        csv_logger_dir, trainer_logger, trainer_cfg = _resolve_fold_loggers(cfg.trainer)
        if csv_logger_dir:
            wandb_logger = instantiate(trainer_logger)
            csv_logger = CSVLogger(save_dir=str(csv_logger_dir), name="", version="")
            # Built from the filtered copy: `logger` is passed explicitly here and
            # `csv_logger_dir` is not a Trainer argument. cfg.trainer itself stays
            # intact so the next fold reads the same configuration.
            trainer = instantiate(trainer_cfg, logger=[wandb_logger, csv_logger])
        else:
            trainer = instantiate(cfg.trainer)
        model = instantiate(cfg.model)
        if cfg.model.compile:
            model = torch.compile(model, mode="default")
        dataset = instantiate(cfg.data).module

        # log hypperparams and drop stuff that shouldn't be logged
        ## Model
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        cfg_dict["model"].pop("_target_")
        cfg_dict["model"]["model"] = cfg_dict["model"].pop("name")
        trainer.logger.log_hyperparams(cfg_dict["model"])

        ## Data
        cfg_dict["data"]["module"].pop("_target_")
        if cfg_dict["data"]["module"]["train_transforms"] is not None:
            cfg_dict["data"]["module"]["train_transforms"] = ".".join(
                cfg_dict["data"]["module"]["train_transforms"]["_target_"].split(".")[
                -2:
                ]
            )
        if cfg_dict["data"]["module"]["test_transforms"] is not None:
            cfg_dict["data"]["module"]["test_transforms"] = ".".join(
                cfg_dict["data"]["module"]["test_transforms"]["_target_"].split(".")[
                -2:
                ]
            )
        cfg_dict["data"]["module"].pop("name")
        trainer.logger.log_hyperparams(cfg_dict["data"]["module"])

        ## Trainer
        cfg_dict["trainer"].pop("_target_")
        cfg_dict["trainer"].pop("callbacks")
        cfg_dict["trainer"].pop("enable_checkpointing")
        cfg_dict["trainer"].pop("enable_progress_bar")
        cfg_dict["trainer"].pop("logger", None)
        cfg_dict["trainer"].pop("num_sanity_val_steps")
        trainer.logger.log_hyperparams(cfg_dict["trainer"])

        # start fitting
        if cfg_dict["val_only"]:
            trainer.validate(model, dataset)
        else:
            trainer.fit(model, dataset)

        wandb.finish()


def main():
    os.environ["WANDB__SERVICE_WAIT"] = "300"
    make_omegaconf_resolvers()
    _train()


if __name__ == "__main__":
    main()
