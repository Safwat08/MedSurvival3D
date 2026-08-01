"""`csv_logger_dir` must not be consumed by the first fold.

cli/train.py popped `logger` and deleted `csv_logger_dir` from cfg.trainer inside the
per-fold loop, so both were gone by fold 1. This pins the config-mutation contract
without standing up a Trainer: the logger configuration a fold sees must not depend
on how many folds ran before it.
"""

from omegaconf import OmegaConf

from medsurvival3d.cli.train import _resolve_fold_loggers


def _trainer_cfg():
    return OmegaConf.create(
        {
            "csv_logger_dir": "/tmp/csvlogs",
            "logger": {"_target_": "lightning.pytorch.loggers.WandbLogger"},
            "max_epochs": 1,
        }
    )


def test_every_fold_sees_the_same_logger_configuration():
    cfg_trainer = _trainer_cfg()

    per_fold = [_resolve_fold_loggers(cfg_trainer) for _ in range(3)]

    assert per_fold[0] == per_fold[1] == per_fold[2]


def test_resolving_leaves_the_shared_config_intact():
    # The actual regression: the old inline version deleted csv_logger_dir and
    # popped logger off the live config, so fold 1 onwards found neither.
    cfg_trainer = _trainer_cfg()

    _resolve_fold_loggers(cfg_trainer)

    assert "csv_logger_dir" in cfg_trainer
    assert "logger" in cfg_trainer


def test_csv_logger_dir_is_reported_for_every_fold():
    cfg_trainer = _trainer_cfg()

    for fold in range(3):
        csv_dir, wandb_cfg, _ = _resolve_fold_loggers(cfg_trainer)
        assert csv_dir == "/tmp/csvlogs", fold
        assert wandb_cfg is not None, fold


def test_absent_csv_logger_dir_yields_no_csv_logger():
    cfg_trainer = OmegaConf.create({"logger": {"_target_": "x"}, "max_epochs": 1})

    csv_dir, wandb_cfg, _ = _resolve_fold_loggers(cfg_trainer)

    assert csv_dir is None
    assert wandb_cfg is not None


def test_trainer_cfg_drops_both_logger_keys():
    # The Trainer is built from this copy, so it must not carry either key —
    # `logger` is passed explicitly and `csv_logger_dir` is not a Trainer argument.
    cfg_trainer = _trainer_cfg()

    _, _, trainer_cfg = _resolve_fold_loggers(cfg_trainer)

    assert "csv_logger_dir" not in trainer_cfg
    assert "logger" not in trainer_cfg
    assert trainer_cfg["max_epochs"] == 1
