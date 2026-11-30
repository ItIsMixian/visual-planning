import numpy as np
import os
from rollout_objective import objective
from lightning.pytorch.callbacks import Callback
import json
import time
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import (
    ARPredictor,
    DisentangledARPredictor,
    Embedder,
    MLP,
    ResidualARPredictor,
    SIGReg,
)
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack


class Timing(Callback):
    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        if trainer.global_step in (0, 20):
            torch.cuda.synchronize()
            if trainer.global_step == 0:
                self.start = time.monotonic()
            else:
                self.warm = time.monotonic()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        if trainer.global_step == 200:
            torch.cuda.synchronize()
            now = time.monotonic()
            with (Path(os.environ["RUN_OUTPUT"]) / "timing.json").open("x") as f:
                json.dump(dict(seconds=now-self.start, steady_seconds_per_step=(now-self.warm)/180,
                               steps=200, batches_per_epoch=int(trainer.num_training_batches),
                               gpu=torch.cuda.get_device_name()), f, indent=2)

def lejepa_forward(self, batch, stage, cfg):
    batch["action"] = torch.nan_to_num(batch["action"], nan=0.)
    pred, emb, _ = objective(self.model, batch, cfg.rollout_mode,
                             cfg.noise_sigma if self.training else 0.)
    sigreg = self.sigreg(emb.transpose(0, 1))
    loss = pred + cfg.loss.sigreg.weight * sigreg
    self.log_dict({f"{stage}/loss":loss.detach(), f"{stage}/pred_loss":pred.detach(),
                   f"{stage}/sigreg_loss":sigreg.detach()}, on_step=True, sync_dist=True)
    return {"loss":loss, "pred_loss":pred, "sigreg_loss":sigreg}

@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    pl.seed_everything(3072,workers=True)
    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue

            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    expected = 11306 if cfg.rollout_mode == "rollout" else 13933
    if len(train) != expected:
        raise ValueError(f"Unexpected training loader length {len(train)}, expected {expected}")
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)

    ##############################
    ##       model / optim      ##
    ##############################

    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim
    predictor_type = cfg.wm.get("predictor_type", "lewm")

    if predictor_type == "lewm":
        predictor = ARPredictor(
            num_frames=cfg.wm.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        )
        predictor_proj = MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        )
        context_cost_weight = 1.0
    elif predictor_type == "residual":
        predictor = ResidualARPredictor(
            num_frames=cfg.wm.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            **cfg.predictor,
        )
        predictor_proj = torch.nn.Identity()
        context_cost_weight = 1.0
    elif predictor_type == "dca":
        predictor = DisentangledARPredictor(
            num_frames=cfg.wm.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            alpha_context=cfg.dca.alpha_context,
            **cfg.predictor,
        )
        predictor_proj = torch.nn.Identity()
        context_cost_weight = cfg.dca.context_cost_weight
    else:
        raise ValueError(f"Unknown predictor_type: {predictor_type}")

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)

    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
        context_cost_weight=context_cost_weight,
    )

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(os.environ["RUN_OUTPUT"]);run_dir.mkdir(parents=True,exist_ok=False)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )

    # Resume-grade checkpoint: weights + optimizer + scheduler + epoch + RNG.
    # `save_last=True` writes `last.ckpt` every epoch; pair with deterministic
    # `subdir` (see config/train/lewm.yaml) so reruns find the same file.
    resume_ckpt_callback = ModelCheckpoint(
        dirpath=run_dir,
        save_last=True,
        save_top_k=0,                 # only keep `last.ckpt`, no metric-based selection
        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )

    # Stop training when validation pred_loss has plateaued. Spot-preempt-aware:
    # the patience counter lives in the EarlyStopping callback's state and is
    # included in `last.ckpt`, so it survives requeues.
    early_stop_callback = EarlyStopping(
        monitor="validate/pred_loss",
        mode="min",
        patience=cfg.get("early_stop", {}).get("patience", 5),
        min_delta=cfg.get("early_stop", {}).get("min_delta", 0.005),
        check_finite=True,
        verbose=True,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback, resume_ckpt_callback, Timing()],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    resume_ckpt_path = run_dir / "last.ckpt"
    print(f"[resume] ckpt_path={resume_ckpt_path} exists={resume_ckpt_path.exists()}")

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=resume_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
