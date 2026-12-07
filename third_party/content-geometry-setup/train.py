import os
import json
import time
import hydra
import torch
import wandb
import logging
import warnings
import threading
import itertools
import sys
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf, open_dict
from einops import rearrange
from accelerate import Accelerator
from torchvision import utils
import torch.distributed as dist
from pathlib import Path
from collections import OrderedDict
from hydra.types import RunMode
from hydra.core.hydra_config import HydraConfig
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from metrics.image_metrics import eval_images
from utils import slice_trajdict_with_t, cfg_to_dict, seed, sample_tensors

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)


def restore_optimizer_state(optimizer, resumed, name):
    """Load the state of `resumed` (an optimizer restored with a checkpoint) into the freshly built
    `optimizer` over the same params and param groups, so a resumed run keeps its AdamW moments.
    Falls back to a fresh state, with a warning, if the two do not match."""
    if resumed is None:
        return
    try:
        optimizer.load_state_dict(resumed.state_dict())
        log.info(f"Restored {name} state from the checkpoint")
    except (ValueError, KeyError, RuntimeError) as e:
        log.warning(f"Could not restore {name} state, starting it fresh: {e}")


def _metric_scalar(value):
    """Detach scalar metrics before accumulation, tracking or JSON output."""
    if isinstance(value, torch.Tensor):
        value = value.detach().item()
    elif isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (int, float)):
        raise TypeError(f"Expected a scalar numeric metric, got {type(value).__name__}")
    return value


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        with open_dict(cfg):
            cfg["saved_folder"] = os.getcwd()
            log.info(f"Model saved dir: {cfg['saved_folder']}")
        cfg_dict = cfg_to_dict(cfg)
        model_name = cfg_dict["saved_folder"].split("outputs/")[-1]
        model_name += f"_{self.cfg.env.name}_f{self.cfg.frameskip}_h{self.cfg.num_hist}_p{self.cfg.num_pred}"

        if HydraConfig.get().mode == RunMode.MULTIRUN:
            log.info(" Multirun setup begin...")
            log.info(f"SLURM_JOB_NODELIST={os.environ['SLURM_JOB_NODELIST']}")
            log.info(f"DEBUGVAR={os.environ['DEBUGVAR']}")
            # ==== init ddp process group ====
            os.environ["RANK"] = os.environ["SLURM_PROCID"]
            os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
            os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
            try:
                dist.init_process_group(
                    backend="nccl",
                    init_method="env://",
                    timeout=timedelta(minutes=5),  # Set a 5-minute timeout
                )
                log.info("Multirun setup completed.")
            except Exception as e:
                log.error(f"DDP setup failed: {e}")
                raise
            torch.distributed.barrier()
            # # ==== /init ddp process group ====

        self.accelerator = Accelerator(log_with="wandb")
        log.info(
            f"rank: {self.accelerator.local_process_index}  model_name: {model_name}"
        )
        self.device = self.accelerator.device
        log.info(f"device: {self.device}   model_name: {model_name}")
        self.base_path = os.path.dirname(os.path.abspath(__file__))

        self.num_reconstruct_samples = self.cfg.training.num_reconstruct_samples
        self.total_epochs = self.cfg.training.epochs
        self.epoch = 0
        self.global_step = 0
        self.run_control = None
        self._boundary_checkpoint = None
        control_cfg = cfg.training.get("run_control", {})
        if control_cfg.get("enabled", False):
            from scripts.maskdelta_run_control import RunControl
            identity_path = Path(os.environ.get("BASELINE_IDENTITY_FILE", control_cfg.get("identity_path", "identity.json")))
            identity = json.loads(identity_path.read_text())
            attempt_dir = Path(os.environ.get("BASELINE_ATTEMPT_DIR", control_cfg.get("attempt_dir", os.getcwd())))
            self.run_control = RunControl(attempt_dir, identity, OmegaConf.to_container(control_cfg, resolve=True)).start()
            if self.accelerator.num_processes != 1:
                raise ValueError("v3 preserves single-GPU, batch-64 optimization")
            if self.cfg.plan_settings.plan_cfg_path is not None:
                raise ValueError("v3 interim planning must run in this allocation, never submit nested jobs")

        assert cfg.training.batch_size % self.accelerator.num_processes == 0, (
            "Batch size must be divisible by the number of processes. "
            f"Batch_size: {cfg.training.batch_size} num_processes: {self.accelerator.num_processes}."
        )

        OmegaConf.set_struct(cfg, False)
        cfg.effective_batch_size = cfg.training.batch_size
        cfg.gpu_batch_size = cfg.training.batch_size // self.accelerator.num_processes
        OmegaConf.set_struct(cfg, True)

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            wandb_run_id = None
            if os.path.exists("hydra.yaml"):
                existing_cfg = OmegaConf.load("hydra.yaml")
                wandb_run_id = existing_cfg["wandb_run_id"]
                log.info(f"Resuming Wandb run {wandb_run_id}")

            wandb_dict = OmegaConf.to_container(cfg, resolve=True)
            _proj = self.cfg.get("wandb_project", None) or f"InfoJEPA_train_{self.cfg.env.name}"
            if self.cfg.debug:
                log.info("WARNING: Running in debug mode...")
                _proj = f"{_proj}_debug"
            self.wandb_run = wandb.init(
                project=_proj,
                config=wandb_dict,
                id=wandb_run_id,
                resume="allow",
            )
            OmegaConf.set_struct(cfg, False)
            cfg.wandb_run_id = self.wandb_run.id
            OmegaConf.set_struct(cfg, True)
            wandb.run.name = "{}".format(model_name)
            with open(os.path.join(os.getcwd(), "hydra.yaml"), "w") as f:
                f.write(OmegaConf.to_yaml(cfg, resolve=True))

        seed(cfg.training.seed)
        log.info(f"Loading dataset from {self.cfg.env.dataset.data_path} ...")
        # Optional (episode id, start frame) per window, for the time-aware stabilizers (NNSpread).
        self.return_index = bool(self.cfg.training.get("return_index", False))
        index_kwargs = {"return_index": True} if self.return_index else {}
        self.datasets, traj_dsets = hydra.utils.call(
            self.cfg.env.dataset,
            num_hist=self.cfg.num_hist,
            num_pred=self.cfg.num_pred,
            frameskip=self.cfg.frameskip,
            **index_kwargs,
        )
        # sparse-stabilization terms (optional `sstab` config node); None when the node is absent
        self.sstab_cfg = self.cfg.get("sstab", None)
        if self.sstab_cfg is not None:
            self.sstab_cfg = OmegaConf.to_container(self.sstab_cfg, resolve=True)
            if self.sstab_cfg.get("spread_weight", 0.0) > 0 and not self.return_index:
                raise ValueError("NNSpread (spread_weight > 0) needs training.return_index=true")

        self.train_traj_dset = traj_dsets["train"]
        self.val_traj_dset = traj_dsets["valid"]

        self.dataloaders = {
            x: torch.utils.data.DataLoader(
                self.datasets[x],
                batch_size=self.cfg.gpu_batch_size,
                shuffle=False, # already shuffled in TrajSlicerDataset
                num_workers=self.cfg.env.num_workers,
                collate_fn=None,
            )
            for x in ["train", "valid"]
        }
        self.grouped_sampler = None
        grouped_cfg = self.cfg.training.get("grouped_sampler", None)
        if grouped_cfg is not None:
            # E episodes x W windows per batch, so far same-episode frames meet in one batch.
            from datasets.traj_dset import EpisodeGroupedSampler
            if self.accelerator.num_processes != 1:
                raise ValueError("training.grouped_sampler is single-process only")
            self.grouped_sampler = EpisodeGroupedSampler(
                self.datasets["train"], batch_size=self.cfg.gpu_batch_size,
                windows_per_episode=grouped_cfg.windows_per_episode,
                min_gap_frames=grouped_cfg.min_gap_frames, seed=self.cfg.training.seed,
            )
            self.dataloaders["train"] = torch.utils.data.DataLoader(
                self.datasets["train"], batch_sampler=self.grouped_sampler,
                num_workers=self.cfg.env.num_workers, collate_fn=None,
            )

        log.info(f"dataloader batch size: {self.cfg.gpu_batch_size}")

        self.dataloaders["train"], self.dataloaders["valid"] = self.accelerator.prepare(
            self.dataloaders["train"], self.dataloaders["valid"]
        )

        self.encoder = None
        self.action_encoder = None
        self.proprio_encoder = None
        self.predictor = None
        self.decoder = None
        self.link = None
        self.train_encoder = self.cfg.model.train_encoder
        self.train_predictor = self.cfg.model.train_predictor
        self.train_decoder = self.cfg.model.train_decoder
        log.info(f"Train encoder, predictor, decoder:\
            {self.cfg.model.train_encoder}\
            {self.cfg.model.train_predictor}\
            {self.cfg.model.train_decoder}")

        self._keys_to_save = [
            "epoch",
        ]
        self._keys_to_save += (
            ["encoder", "encoder_optimizer"] if self.train_encoder else []
        )
        self._keys_to_save += (
            ["predictor", "predictor_optimizer", "action_encoder_optimizer"]
            if self.train_predictor and self.cfg.has_predictor
            else []
        )
        self._keys_to_save += (
            ["decoder", "decoder_optimizer"]
            if self.train_decoder and self.cfg.has_decoder
            else []
        )
        self._keys_to_save += ["action_encoder", "proprio_encoder"]

        link_cfg = self.cfg.get("link", None)
        if link_cfg is not None and link_cfg.get("_target_", None) is not None:
            self._keys_to_save += ["link"]

        self.init_models()
        self.init_optimizers()

        self.epoch_log = OrderedDict()

    def checkpoint_payload(self):
        result = {}
        for key in self._keys_to_save:
            value = self.__dict__[key]
            result[key] = self.accelerator.unwrap_model(value) if hasattr(value, "module") else value
        if getattr(self, "run_control", None) is not None:
            from scripts.baseline_reconciliation_training import config_identity
            result.update(global_step=self.global_step, epoch_complete=True,
                          checkpoint_kind="completed_epoch", resume_supported=False,
                          identity=self.run_control.identity, config_sha256=config_identity(self.cfg))
        return result

    def save_ckpt(self):
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            if not os.path.exists("checkpoints"):
                os.makedirs("checkpoints")
            ckpt = self.checkpoint_payload()
            for name in ("model_latest.pth", f"model_{self.epoch}.pth"):
                # write then rename: a save cut off by preemption never leaves a truncated checkpoint
                if getattr(self, "run_control", None) is not None:
                    from scripts.baseline_reconciliation_training import atomic_checkpoint
                    atomic_checkpoint(Path("checkpoints") / name, ckpt)
                else:
                    torch.save(ckpt, f"checkpoints/{name}.tmp")
                    os.replace(f"checkpoints/{name}.tmp", f"checkpoints/{name}")
            log.info("Saved model to {}".format(os.getcwd()))
            ckpt_path = os.path.join(os.getcwd(), f"checkpoints/model_{self.epoch}.pth")
        else:
            ckpt_path = None
        model_name = self.cfg["saved_folder"].split("outputs/")[-1]
        model_epoch = self.epoch
        return ckpt_path, model_name, model_epoch

    def load_ckpt(self, filename="model_latest.pth"):
        ckpt = torch.load(filename)
        for k, v in ckpt.items():
            self.__dict__[k] = v
        not_in_ckpt = set(self._keys_to_save) - set(ckpt.keys())
        if len(not_in_ckpt):
            log.warning("Keys not found in ckpt: %s", not_in_ckpt)

    def init_models(self):
        sstab_cfg = getattr(self, "sstab_cfg", None)
        model_ckpt = Path(self.cfg.saved_folder) / "checkpoints" / "model_latest.pth"
        if self.run_control is not None:
            resume = self.cfg.training.run_control.get("resume_checkpoint", None)
            if model_ckpt.exists() and not resume:
                raise ValueError("v3 rejects approximate legacy resume; start a fresh attempt")
            if resume:
                from scripts.baseline_reconciliation_training import validate_boundary
                self._boundary_checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
                validate_boundary(self._boundary_checkpoint, self.cfg, self.datasets, self.run_control.identity)
                for key in self._keys_to_save:
                    if key in self._boundary_checkpoint:
                        self.__dict__[key] = self._boundary_checkpoint[key]
                # Only the narrowly verified boundary may skip initialization.
                model_ckpt = Path(resume)
        if model_ckpt.exists():
            if self.run_control is None:
                self.load_ckpt(model_ckpt)
            log.info(f"Resuming from epoch {self.epoch}: {model_ckpt}")

        # initialize encoder
        if self.encoder is None:
            self.encoder = hydra.utils.instantiate(
                self.cfg.encoder,
            )
        if not self.train_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        if self.run_control is None or self.proprio_encoder is None:
            self.proprio_encoder = hydra.utils.instantiate(
                self.cfg.proprio_encoder,
                in_chans=self.datasets["train"].proprio_dim,
                emb_dim=self.cfg.proprio_emb_dim,
            )
        proprio_emb_dim = self.proprio_encoder.emb_dim
        print(f"Proprio encoder type: {type(self.proprio_encoder)}")
        self.proprio_encoder = self.accelerator.prepare(self.proprio_encoder)

        if self.run_control is None or self.action_encoder is None:
            self.action_encoder = hydra.utils.instantiate(
                self.cfg.action_encoder,
                in_chans=self.datasets["train"].action_dim,
                emb_dim=self.cfg.action_emb_dim,
            )
        action_emb_dim = self.action_encoder.emb_dim
        print(f"Action encoder type: {type(self.action_encoder)}")

        self.action_encoder = self.accelerator.prepare(self.action_encoder)

        if self.accelerator.is_main_process:
            self.wandb_run.watch(self.action_encoder)
            self.wandb_run.watch(self.proprio_encoder)

        # initialize predictor
        if self.encoder.latent_ndim == 1:  # if feature is 1D
            num_patches = 1
        else:
            decoder_scale = 16  # from vqvae
            num_side_patches = self.cfg.img_size // decoder_scale
            num_patches = num_side_patches**2

        if self.cfg.concat_dim == 0:
            num_patches += 2

        action_conditioning = self.cfg.get("action_conditioning", "concat")
        if self.cfg.has_predictor:
            mask_cfg = self.cfg.get("update_mask", None)
            expects_mask = mask_cfg is not None and mask_cfg.get("_target_", None) is not None
            if expects_mask:
                if not self.cfg.get("residual", False) or action_conditioning != "adaln":
                    raise ValueError("learned update masks require residual=true and adaln conditioning")
                declared_link = self.cfg.get("link", None)
                if declared_link is not None and declared_link.get("kind", "identity") != "identity":
                    raise ValueError("learned update masks require link=identity")
            if self.predictor is None:
                if action_conditioning == "adaln" and self.cfg.predictor.get("concat_action", False):
                    # action embedding concatenated to the latent (models/paper_faithful.py); any width
                    pred_cfg = OmegaConf.to_container(self.cfg.predictor, resolve=True)
                    pred_cfg.pop("concat_action")
                    self.predictor = hydra.utils.instantiate(
                        pred_cfg, num_frames=self.cfg.num_hist, num_patches=self.encoder.num_patches,
                        input_dim=self.encoder.emb_dim, action_dim=action_emb_dim,
                    )
                elif action_conditioning == "adaln":
                    assert action_emb_dim == self.encoder.emb_dim, (
                        f"adaln requires action_emb_dim ({action_emb_dim}) == "
                        f"encoder.emb_dim ({self.encoder.emb_dim})"
                    )
                    self.predictor = hydra.utils.instantiate(
                        self.cfg.predictor,
                        num_frames=self.cfg.num_hist,
                        num_patches=self.encoder.num_patches,
                        input_dim=self.encoder.emb_dim,
                        hidden_dim=self.encoder.emb_dim,
                        output_dim=self.encoder.emb_dim,
                    )
                else:
                    self.predictor = hydra.utils.instantiate(
                        self.cfg.predictor,
                        num_patches=num_patches,
                        num_frames=self.cfg.num_hist,
                        dim=self.encoder.emb_dim
                        + (
                            proprio_emb_dim * self.cfg.num_proprio_repeat
                            + action_emb_dim * self.cfg.num_action_repeat
                        )
                        * (self.cfg.concat_dim),
                    )
                if expects_mask:
                    self.predictor = hydra.utils.instantiate(
                        mask_cfg,
                        predictor=self.predictor,
                        state_dim=self.encoder.emb_dim,
                        action_dim=action_emb_dim,
                    )
                if sstab_cfg is not None:
                    # spike-and-slab change head and/or inverse-dynamics head (sparse stabilization)
                    from models.sparse_stabilization import build_step_predictor
                    self.predictor = build_step_predictor(
                        self.predictor, sstab_cfg, state_dim=self.encoder.emb_dim,
                        num_tokens=self.encoder.num_patches, action_dim=self.datasets["train"].action_dim,
                    )
            from models.update_mask import validate_update_mask_config
            validate_update_mask_config(self.predictor, mask_cfg, self.encoder.emb_dim, action_emb_dim)
            if sstab_cfg is not None:
                from models.sparse_stabilization import validate_step_predictor
                validate_step_predictor(self.predictor, sstab_cfg)
            if not self.train_predictor:
                for param in self.predictor.parameters():
                    param.requires_grad = False

        # initialize decoder
        if self.cfg.has_decoder:
            if self.decoder is None:
                if self.cfg.env.decoder_path is not None:
                    decoder_path = os.path.join(
                        self.base_path, self.cfg.env.decoder_path
                    )
                    ckpt = torch.load(decoder_path)
                    if isinstance(ckpt, dict):
                        self.decoder = ckpt["decoder"]
                    else:
                        self.decoder = torch.load(decoder_path)
                    log.info(f"Loaded decoder from {decoder_path}")
                else:
                    self.decoder = hydra.utils.instantiate(
                        self.cfg.decoder,
                        emb_dim=self.encoder.emb_dim,  # 384
                    )
            if not self.train_decoder:
                for param in self.decoder.parameters():
                    param.requires_grad = False
        self.encoder, self.predictor, self.decoder = self.accelerator.prepare(
            self.encoder, self.predictor, self.decoder
        )

        self.regularizer = None
        reg_cfg = self.cfg.get("regularizer", None)
        if reg_cfg is not None and reg_cfg.get("_target_", None) is not None:
            self.regularizer = hydra.utils.instantiate(reg_cfg).to(self.device)
            log.info(f"Regularizer: {type(self.regularizer).__name__}")

        self.z_regularizer = None  # optional second regularizer on the code z (IS-ΔWM)
        zreg_cfg = self.cfg.get("z_regularizer", None)
        if zreg_cfg is not None and zreg_cfg.get("_target_", None) is not None:
            self.z_regularizer = hydra.utils.instantiate(zreg_cfg).to(self.device)
            log.info(f"z regularizer: {type(self.z_regularizer).__name__}, weight {self.cfg.get('z_reg_weight', 0.0)}")

        link_cfg = self.cfg.get("link", None)
        if self.link is None and link_cfg is not None and link_cfg.get("_target_", None) is not None:
            self.link = hydra.utils.instantiate(link_cfg).to(self.device)
            log.info(f"Link: {getattr(self.link, 'kind', None)}")

        self.model = hydra.utils.instantiate(
            self.cfg.model,
            encoder=self.encoder,
            proprio_encoder=self.proprio_encoder,
            action_encoder=self.action_encoder,
            predictor=self.predictor,
            decoder=self.decoder,
            proprio_dim=proprio_emb_dim,
            action_dim=action_emb_dim,
            concat_dim=self.cfg.concat_dim,
            num_action_repeat=self.cfg.num_action_repeat,
            num_proprio_repeat=self.cfg.num_proprio_repeat,
            action_conditioning=action_conditioning,
            regularizer=self.regularizer,
            reg_weight=self.cfg.get("reg_weight", 0.0),
            detach_target=self.cfg.get("detach_target", True),
            link=self.link,
            lamb_var=self.cfg.get("lamb_var", 0.0),
            lamb_cov=self.cfg.get("lamb_cov", 0.0),
            var_space=self.cfg.get("var_space", "u"),
            residual=self.cfg.get("residual", False),
            z_regularizer=self.z_regularizer,
            z_reg_weight=self.cfg.get("z_reg_weight", 0.0),
            slow_weight=self.cfg.get("slow_weight", 0.0),
            slow_fraction=self.cfg.get("slow_fraction", 0.125),
            pred_loss=self.cfg.get("pred_loss", "mse"),
            pred_abs_eps=self.cfg.get("pred_abs_eps", 0.01),
            pred_abs_eps_start=self.cfg.get("pred_abs_eps_start", None),
            pred_abs_eps_steps=self.cfg.get("pred_abs_eps_steps", 0),
            move_weight=self.cfg.get("move_weight", 0.0),
            update_l1_weight=self.cfg.get("update_l1_weight", 0.0),
            mask_weight=self.cfg.get("mask_weight", 0.0),
            update_reg_input=self.cfg.get("update_reg_input", "final"),
            update_reg_scale=self.cfg.get("update_reg_scale", 1.0),
            update_reg_target_link=hydra.utils.instantiate(self.cfg.update_reg_target_link).to(self.device)
                if self.cfg.get("update_reg_target_link", None) is not None else None,
            mask_cost_mode=self.cfg.get("mask_cost_mode", "expected_l0"),
            mask_target_activity=self.cfg.get("mask_target_activity", None),
            sstab=sstab_cfg,
        )

        if model_ckpt.exists() and getattr(self.model, "sstab", None) is not None:
            # resume the change-price schedule where the completed epochs left it
            per_epoch = len(self.dataloaders["train"])
            if self.cfg.training.get("max_train_batches", None) is not None:
                per_epoch = min(per_epoch, self.cfg.training.max_train_batches)
            self.model.sstab.updates = self.epoch * per_epoch

        if self.cfg.get("mup", False) and not model_ckpt.exists():
            from models.mup import mup_init_
            if self.train_encoder:
                mup_init_(self.encoder, tag="encoder")
            if self.predictor is not None:
                mup_init_(self.predictor, tag="predictor")
            if self.decoder is not None and self.train_decoder:
                mup_init_(self.decoder, tag="decoder")
            log.info("Applied muP init to trained scratch modules "
                     f"(encoder={self.train_encoder}, predictor={self.predictor is not None}, "
                     f"decoder={self.decoder is not None and self.train_decoder}).")

        if "update_mask" in self.cfg and self.accelerator.is_main_process:
            def parameter_counts(module):
                if module is None:
                    return {"total": 0, "trainable": 0}
                return {
                    "total": sum(p.numel() for p in module.parameters()),
                    "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
                }

            base_predictor = getattr(self.predictor, "module", self.predictor)
            counts = {
                "encoder": parameter_counts(self.encoder),
                "predictor": parameter_counts(self.predictor),
                "amplitude_predictor": parameter_counts(getattr(base_predictor, "predictor", base_predictor)),
                "gate": parameter_counts(getattr(base_predictor, "gate", None)),
                "action_encoder": parameter_counts(self.action_encoder),
                "unused_proprio_encoder": parameter_counts(self.proprio_encoder),
                "unique_model_total": parameter_counts(self.model),
            }
            Path("parameter_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
            log.info("Parameter counts: %s", counts)

    def init_optimizers(self):
        # optimizers that load_ckpt restored with a resumed checkpoint (None on a fresh run); their
        # state is carried into the optimizers built below
        resumed = {k: self.__dict__.get(k) for k in
                   ("encoder_optimizer", "predictor_optimizer", "action_encoder_optimizer", "decoder_optimizer")}
        mup = self.cfg.get("mup", False)
        if mup:
            from models.mup import mup_param_groups
            mup_lr = self.cfg.training.get("mup_lr", self.cfg.training.predictor_lr)
            mup_wd = self.cfg.training.get("mup_weight_decay", 0.01)
            mup_bw = self.cfg.training.get("mup_base_width", self.cfg.get("embed_dim", 384))

        if self.train_encoder:
            if mup:
                self.encoder_optimizer = torch.optim.AdamW(
                    mup_param_groups(self.encoder, mup_lr, mup_bw, weight_decay=mup_wd, tag="encoder"),
                    lr=mup_lr, eps=1e-15,
                )
            else:
                self.encoder_optimizer = torch.optim.Adam(
                    self.encoder.parameters(),
                    lr=self.cfg.training.encoder_lr,
                )
            self.encoder_optimizer = self.accelerator.prepare(self.encoder_optimizer)
            restore_optimizer_state(self.encoder_optimizer, resumed["encoder_optimizer"], "encoder_optimizer")
        else:
            self.encoder_optimizer = None
        if self.cfg.has_predictor:
            if mup:
                self.predictor_optimizer = torch.optim.AdamW(
                    mup_param_groups(self.predictor, mup_lr, mup_bw, weight_decay=mup_wd, tag="predictor"),
                    lr=mup_lr, eps=1e-15,
                )
            else:
                self.predictor_optimizer = torch.optim.AdamW(
                    self.predictor.parameters(),
                    lr=self.cfg.training.predictor_lr,
                )
            self.predictor_optimizer = self.accelerator.prepare(
                self.predictor_optimizer
            )
            restore_optimizer_state(self.predictor_optimizer, resumed["predictor_optimizer"], "predictor_optimizer")

            if mup:
                act_groups = mup_param_groups(self.action_encoder, mup_lr, mup_bw, weight_decay=mup_wd, tag="action_encoder") \
                    + mup_param_groups(self.proprio_encoder, mup_lr, mup_bw, weight_decay=mup_wd, tag="proprio_encoder")
                self.action_encoder_optimizer = torch.optim.AdamW(
                    act_groups, lr=mup_lr, eps=1e-15,
                )
            else:
                self.action_encoder_optimizer = torch.optim.AdamW(
                    itertools.chain(
                        self.action_encoder.parameters(), self.proprio_encoder.parameters()
                    ),
                    lr=self.cfg.training.action_encoder_lr,
                )
            self.action_encoder_optimizer = self.accelerator.prepare(
                self.action_encoder_optimizer
            )
            restore_optimizer_state(self.action_encoder_optimizer, resumed["action_encoder_optimizer"],
                                    "action_encoder_optimizer")

        if self.cfg.has_decoder:
            if mup:
                self.decoder_optimizer = torch.optim.AdamW(
                    mup_param_groups(self.decoder, mup_lr, mup_bw, weight_decay=mup_wd, tag="decoder"),
                    lr=mup_lr, eps=1e-15,
                )
            else:
                self.decoder_optimizer = torch.optim.Adam(
                    self.decoder.parameters(), lr=self.cfg.training.decoder_lr
                )
            self.decoder_optimizer = self.accelerator.prepare(self.decoder_optimizer)
            restore_optimizer_state(self.decoder_optimizer, resumed["decoder_optimizer"], "decoder_optimizer")

    def monitor_jobs(self, lock):
        """
        check planning eval jobs' status and update logs
        """
        while True:
            with lock:
                finished_jobs = [
                    job_tuple for job_tuple in self.job_set if job_tuple[2].done()
                ]
                for epoch, job_name, job in finished_jobs:
                    result = job.result()
                    print(f"Logging result for {job_name} at epoch {epoch}: {result}")
                    log_data = {
                        f"{job_name}/{key}": value for key, value in result.items()
                    }
                    log_data["epoch"] = epoch
                    self.wandb_run.log(log_data)
                    self.job_set.remove((epoch, job_name, job))
            time.sleep(1)

    def run(self):
        if getattr(self, "run_control", None) is not None:
            try:
                return self._run_v3()
            except BaseException as error:
                from scripts.maskdelta_run_control import atomic_json
                from scripts.baseline_reconciliation_training import InvalidNumerics
                status = "invalid_numerics" if isinstance(error, InvalidNumerics) else "failed_infrastructure"
                atomic_json(self.run_control.attempt_dir / "failure_event.json", {
                    **self.run_control.identity, "status": status, "global_step": self.global_step,
                    "error_type": type(error).__name__, "message": str(error),
                    "diagnostic_checkpoint": getattr(self, "_last_snapshot", None),
                })
                self.run_control.terminal(status, self.global_step, reason=str(error), diagnosed_infrastructure=False,
                    diagnostic_checkpoint=getattr(self, "_last_snapshot", None))
                raise
            finally:
                self.run_control.close()
        if self.accelerator.is_main_process:
            executor = ThreadPoolExecutor(max_workers=4)
            self.job_set = set()
            lock = threading.Lock()

            self.monitor_thread = threading.Thread(
                target=self.monitor_jobs, args=(lock,), daemon=True
            )
            self.monitor_thread.start()

        init_epoch = self.epoch + 1  # epoch starts from 1
        # training.epochs is the total: a resumed run (e.g. requeued after preemption) stops there too
        for epoch in range(init_epoch, self.total_epochs + 1):
            self.epoch = epoch
            self.accelerator.wait_for_everyone()
            self.train()
            self.accelerator.wait_for_everyone()
            self.val()
            # Preserve the trained epoch even if a metric sink fails afterward.
            checkpoint = None
            if self.epoch % self.cfg.training.save_every_x_epoch == 0:
                checkpoint = self.save_ckpt()
            self.logs_flash(step=self.epoch)
            if checkpoint is not None:
                ckpt_path, model_name, model_epoch = checkpoint
                if (
                    self.cfg.plan_settings.plan_cfg_path is not None
                    and ckpt_path is not None
                ):  # ckpt_path is only not None for main process
                    from plan import build_plan_cfg_dicts, launch_plan_jobs

                    cfg_dicts = build_plan_cfg_dicts(
                        plan_cfg_path=os.path.join(
                            self.base_path, self.cfg.plan_settings.plan_cfg_path
                        ),
                        ckpt_base_path=self.cfg.ckpt_base_path,
                        model_name=model_name,
                        model_epoch=model_epoch,
                        planner=self.cfg.plan_settings.planner,
                        goal_source=self.cfg.plan_settings.goal_source,
                        goal_H=self.cfg.plan_settings.goal_H,
                        alpha=self.cfg.plan_settings.alpha,
                    )
                    jobs = launch_plan_jobs(
                        epoch=self.epoch,
                        cfg_dicts=cfg_dicts,
                        plan_output_dir=os.path.join(
                            os.getcwd(), "submitit-evals", f"epoch_{self.epoch}"
                        ),
                    )
                    with lock:
                        self.job_set.update(jobs)
        if self.cfg.get("final_diagnostics", False) and self.accelerator.is_main_process:
            self._final_diagnostics()

    def _final_diagnostics(self):
        """The v3 fixed diagnostics (state probes, step support/energy, rollout curves) on the
        final model, for runs outside the v3 campaign controller."""
        from types import SimpleNamespace
        from scripts.baseline_reconciliation_training import FixedDiagnostics
        from scripts.maskdelta_run_control import atomic_json
        preflight = self.cfg.env.dataset.get("n_rollout", None) is not None  # tiny pipeline checks
        self.run_control = SimpleNamespace(config={"preflight": preflight}, attempt_dir=Path(os.getcwd()))
        self.global_step = self.epoch * len(self.dataloaders["train"])
        try:
            record = FixedDiagnostics(self).run(self, probe=True)
            atomic_json(Path("diagnostics_final.json"), record)
        finally:
            self.run_control = None

    def _diagnose_v3(self, *, epoch_complete=False, force_snapshot=False):
        from scripts.baseline_reconciliation_training import FixedDiagnostics, tensors_finite, InvalidNumerics
        from scripts.maskdelta_run_control import atomic_json, canonical_hash, evaluate_stop_policy
        if not tensors_finite(self.model.parameters()):
            raise InvalidNumerics("nonfinite parameters before fixed diagnostics")
        if not hasattr(self, "_fixed_diagnostics"):
            self._fixed_diagnostics = FixedDiagnostics(self)
            self._diagnostic_records = []
        self.run_control.progress("diagnostic", self.global_step)
        record = self._fixed_diagnostics.run(self, probe=epoch_complete)
        record.update(identity=self.run_control.identity, epoch_complete=epoch_complete)
        record["evidence_sha256"] = canonical_hash(record)
        path = self.run_control.attempt_dir / "diagnostics" / f"step_{self.global_step:06d}.json"
        atomic_json(path, record)
        self._diagnostic_records.append(record)
        cell = json.loads(Path(os.environ["BASELINE_CELL_FILE"]).read_text())
        disabled_path = Path(os.environ["BASELINE_CAMPAIGN_ROOT"]) / "structural_pruning_disabled.json"
        disabled_families = []
        if disabled_path.exists():
            disabled = json.loads(disabled_path.read_text())
            if (disabled.get("source_sha256") != self.run_control.identity["source_sha256"]
                    or disabled.get("policy_sha256") != self.run_control.identity["policy_sha256"]):
                raise ValueError("Structural-pruning override has a mismatched source or policy")
            disabled_families = disabled["families"]
        decision = evaluate_stop_policy(cell, self._diagnostic_records, disabled_families=disabled_families)
        atomic_json(self.run_control.attempt_dir / "policy_shadow.json", dict(decision, global_step=self.global_step))
        if decision["stop"] and not self.run_control.config.get("shadow_mode", True):
            request = dict(schema_version=1, **self.run_control.identity, requested_at_step=self.global_step,
                           reason=decision["reason"], evidence=decision["evidence"])
            atomic_json(self.run_control.attempt_dir / "stop_request.json", request)
        if force_snapshot or self.global_step == 15000 or epoch_complete:
            return self._snapshot_v3(epoch_complete=epoch_complete)
        return None

    def _snapshot_v3(self, *, epoch_complete=False):
        from scripts.baseline_reconciliation_training import atomic_checkpoint, tensors_finite, InvalidNumerics
        if not tensors_finite(self.model.parameters()):
            raise InvalidNumerics("nonfinite parameters before diagnostic checkpoint")
        payload = self.checkpoint_payload()
        payload.update(checkpoint_kind="diagnostic", resume_supported=False, epoch_complete=epoch_complete,
                       epoch=self.epoch, global_step=self.global_step)
        self.run_control.progress("checkpoint", self.global_step)
        path = Path("checkpoints") / f"diagnostic_step_{self.global_step}.pth"
        if not path.exists():
            self._last_snapshot = atomic_checkpoint(path, payload)
        return getattr(self, "_last_snapshot", None)

    def _stop_v3(self, request):
        from scripts.maskdelta_run_control import atomic_json, evaluate_stop_policy
        if request["reason"] == "persistent_zero_update":
            cell = json.loads(Path(os.environ["BASELINE_CELL_FILE"]).read_text())
            disabled_path = Path(os.environ["BASELINE_CAMPAIGN_ROOT"]) / "structural_pruning_disabled.json"
            disabled_families = json.loads(disabled_path.read_text())["families"] if disabled_path.exists() else []
            decision = evaluate_stop_policy(cell, getattr(self, "_diagnostic_records", []), disabled_families=disabled_families)
            if not decision["stop"] or decision["evidence"] != request.get("evidence"):
                raise ValueError("Scientific stop request is unsupported by this attempt's fixed evidence")
        snapshot = self._snapshot_v3(epoch_complete=False)
        status = "cancelled_by_user" if request["reason"] == "explicit_user_stop" else "stopped_by_policy"
        self.run_control.terminal(status, self.global_step, epoch_complete=False,
                                  completed_epoch=self.epoch - 1, reason=request["reason"],
                                  evidence=request.get("evidence", []), diagnostic_checkpoint=snapshot)
        atomic_json(self.run_control.attempt_dir / "stop_acknowledgement.json", {
            **self.run_control.identity, "global_step": self.global_step, "request": request,
        })
        return False

    def _run_v3(self):
        from scripts.baseline_reconciliation_training import isolated_observation, restore_boundary, boundary_payload, atomic_checkpoint, tensors_finite, InvalidNumerics
        cfg = self.run_control.config
        if self._boundary_checkpoint is not None:
            restore_boundary(self, self._boundary_checkpoint)
            self._boundary_checkpoint = None
        max_updates = int(cfg["max_updates"])
        if len(self.dataloaders["train"]) * self.total_epochs != max_updates:
            raise ValueError("Planned maximum updates differs from the exact two-epoch data budget")
        for epoch in range(self.epoch + 1, self.total_epochs + 1):
            self.epoch = epoch
            self.run_control.progress("training", self.global_step)
            if self.train() is False:
                return
            request = self.run_control.poll_stop(self.global_step)
            if request is not None:
                return self._stop_v3(request)
            if not tensors_finite(self.model.parameters()):
                raise InvalidNumerics("nonfinite parameters at completed-epoch boundary")
            self.run_control.progress("diagnostic", self.global_step)
            # Existing validation mutates NumPy RNG; isolate it for every v3 path.
            with isolated_observation(self.model):
                self.val()
            snapshot = self._diagnose_v3(epoch_complete=True)
            self.run_control.progress("checkpoint", self.global_step)
            self.save_ckpt()
            self.logs_flash(step=self.epoch)
            if epoch == 1 and not cfg.get("preflight", False):
                import subprocess
                self.run_control.progress("planning", self.global_step)
                subprocess.run([sys.executable, str(Path(self.base_path) / "scripts/baseline_reconciliation_worker.py"),
                    "interim", "--root", os.environ["BASELINE_CAMPAIGN_ROOT"],
                    "--index", os.environ["BASELINE_CELL_INDEX"], "--checkpoint", snapshot["path"]], check=True)
                self.run_control.progress("checkpoint", self.global_step)
            if epoch == 1 and cfg.get("segment_epochs", 2) == 1:
                if not cfg.get("continuation_verified", False):
                    raise ValueError("Optional epoch screening is blocked until exact continuation is verified")
                continuation = atomic_checkpoint(Path("checkpoints/epoch_boundary_v3.pth"), boundary_payload(self))
                self.run_control.terminal("segment_complete_awaiting_selection", self.global_step,
                    epoch_complete=True, completed_epoch=1, continuation_checkpoint=continuation,
                    diagnostic_checkpoint=snapshot)
                return
        if self.global_step != max_updates:
            raise ValueError("Clean exit without the full planned update budget")
        self.run_control.terminal("complete_full", self.global_step, epoch_complete=True,
                                  completed_epoch=self.epoch, diagnostic_checkpoint=snapshot)

    def err_eval_single(self, z_pred, z_tgt):
        logs = {}
        for k in z_pred.keys():
            loss = self.model.emb_criterion(z_pred[k], z_tgt[k])
            logs[k] = loss
        return logs

    def err_eval(self, z_out, z_tgt, state_tgt=None):
        """
        z_pred: (b, n_hist, n_patches, emb_dim), doesn't include action dims
        z_tgt: (b, n_hist, n_patches, emb_dim), doesn't include action dims
        state:  (b, n_hist, dim)
        """
        logs = {}
        slices = {
            "full": (None, None),
            "pred": (-self.model.num_pred, None),
            "next1": (-self.model.num_pred, -self.model.num_pred + 1),
        }
        for name, (start_idx, end_idx) in slices.items():
            z_out_slice = slice_trajdict_with_t(
                z_out, start_idx=start_idx, end_idx=end_idx
            )
            z_tgt_slice = slice_trajdict_with_t(
                z_tgt, start_idx=start_idx, end_idx=end_idx
            )
            z_err = self.err_eval_single(z_out_slice, z_tgt_slice)

            logs.update({f"z_{k}_err_{name}": v for k, v in z_err.items()})

        return logs

    def _save_step_ckpt(self, updates):
        """Checkpoint after `updates` optimizer steps (training.save_steps), for acquisition curves."""
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        path = Path("checkpoints") / f"step_{updates}.pth"
        if path.exists():
            return
        path.parent.mkdir(exist_ok=True)
        payload = self.checkpoint_payload()
        payload.update(epoch=self.epoch, updates=updates, checkpoint_kind="step")
        torch.save(payload, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)

    def train(self):
        train_started = time.monotonic()
        train_batches = 0
        max_batches = self.cfg.training.get("max_train_batches", None)  # short calibration runs
        save_steps = set(self.cfg.training.get("save_steps", None) or [])
        if save_steps:
            # epochs count from 1 and resume only from epoch boundaries, so this is the run's update count
            per_epoch = len(self.dataloaders["train"]) if max_batches is None else min(max_batches, len(self.dataloaders["train"]))
            updates = (self.epoch - 1) * per_epoch
            if updates == 0 and 0 in save_steps:
                self._save_step_ckpt(0)
        metric_every = self.cfg.training.get("metric_every_batches", 1000)
        if getattr(self, "grouped_sampler", None) is not None:
            self.grouped_sampler.set_epoch(self.epoch)
        for i, data in enumerate(
            tqdm(self.dataloaders["train"], desc=f"Epoch {self.epoch} Train")
        ):
            if max_batches is not None and i >= max_batches:
                break
            obs, act, state, index = data if getattr(self, "return_index", False) else (*data, None)
            plot = i == 0  # only plot from the first batch
            self.model.train()
            z_out, visual_out, visual_reconstructed, loss, loss_components = self.model(
                obs, act, **({"index": index} if index is not None else {})
            )
            control = getattr(self, "run_control", None)
            if control is not None and not torch.isfinite(loss.detach()).all().item():
                from scripts.baseline_reconciliation_training import InvalidNumerics
                raise InvalidNumerics("nonfinite loss before backward")

            if self.encoder_optimizer is not None:
                self.encoder_optimizer.zero_grad()
            if self.cfg.has_decoder:
                self.decoder_optimizer.zero_grad()
            if self.cfg.has_predictor:
                self.predictor_optimizer.zero_grad()
                self.action_encoder_optimizer.zero_grad()

            self.accelerator.backward(loss)
            if control is not None:
                from scripts.baseline_reconciliation_training import tensors_finite, InvalidNumerics
                if not tensors_finite(parameter.grad for parameter in self.model.parameters() if parameter.grad is not None):
                    raise InvalidNumerics("nonfinite gradients before optimizer step")

            if self.model.train_encoder:
                self.encoder_optimizer.step()
            if self.cfg.has_decoder and self.model.train_decoder:
                self.decoder_optimizer.step()
            if self.cfg.has_predictor and self.model.train_predictor:
                self.predictor_optimizer.step()
                self.action_encoder_optimizer.step()

            if save_steps:
                updates += 1
                if updates in save_steps:
                    self._save_step_ckpt(updates)

            if control is not None:
                self.global_step += 1
                control.progress("training", self.global_step, epoch=self.epoch)
                if self.global_step % 1000 == 0 and not tensors_finite(self.model.parameters()):
                    raise InvalidNumerics("nonfinite parameters after optimizer step")

            loss = self.accelerator.gather_for_metrics(loss).mean()

            loss_components = self.accelerator.gather_for_metrics(loss_components)
            loss_components = {
                key: value.mean().item() for key, value in loss_components.items()
            }
            if control is not None and any(not np.isfinite(value) for value in loss_components.values()):
                raise InvalidNumerics("nonfinite training metric after optimizer step")
            if (control is not None and (self.global_step == 1 or self.global_step % control.config.get("metric_every_updates", 1000) == 0)) or (control is None and "update_mask" in self.cfg and (i == 0 or (i + 1) % metric_every == 0)):
                self.logs_save({
                    "epoch": self.epoch, "train_batch": i + 1,
                    **({"global_step": self.global_step} if control is not None else {}),
                    "train_elapsed_seconds": time.monotonic() - train_started,
                    **{f"train_{key}": value for key, value in loss_components.items()},
                })
            if self.cfg.has_decoder and plot:
                # only eval images when plotting due to speed
                if self.cfg.has_predictor:
                    z_obs_out, z_act_out = self.model.separate_emb(z_out)
                    z_gt = self.model.encode_obs_linked(obs)  # linked, to match z_obs_out
                    z_tgt = slice_trajdict_with_t(z_gt, start_idx=self.model.num_pred)

                    state_tgt = state[:, -self.model.num_hist :]  # (b, num_hist, dim)
                    err_logs = self.err_eval(z_obs_out, z_tgt)

                    err_logs = self.accelerator.gather_for_metrics(err_logs)
                    err_logs = {
                        key: value.mean().item() for key, value in err_logs.items()
                    }
                    err_logs = {f"train_{k}": [v] for k, v in err_logs.items()}

                    self.logs_update(err_logs)

                if visual_out is not None:
                    for t in range(
                        self.cfg.num_hist, self.cfg.num_hist + self.cfg.num_pred
                    ):
                        img_pred_scores = eval_images(
                            visual_out[:, t - self.cfg.num_pred], obs["visual"][:, t]
                        )
                        img_pred_scores = self.accelerator.gather_for_metrics(
                            img_pred_scores
                        )
                        img_pred_scores = {
                            f"train_img_{k}_pred": [v.mean().item()]
                            for k, v in img_pred_scores.items()
                        }
                        self.logs_update(img_pred_scores)

                if visual_reconstructed is not None:
                    for t in range(obs["visual"].shape[1]):
                        img_reconstruction_scores = eval_images(
                            visual_reconstructed[:, t], obs["visual"][:, t]
                        )
                        img_reconstruction_scores = self.accelerator.gather_for_metrics(
                            img_reconstruction_scores
                        )
                        img_reconstruction_scores = {
                            f"train_img_{k}_reconstructed": [v.mean().item()]
                            for k, v in img_reconstruction_scores.items()
                        }
                        self.logs_update(img_reconstruction_scores)

                self.plot_samples(
                    obs["visual"],
                    visual_out,
                    visual_reconstructed,
                    self.epoch,
                    batch=i,
                    num_samples=self.num_reconstruct_samples,
                    phase="train",
                )

            loss_components = {f"train_{k}": [v] for k, v in loss_components.items()}
            self.logs_update(loss_components, weight=obs["visual"].shape[0])
            train_batches += 1
            if control is not None:
                # Epoch-boundary diagnostics follow validation, rather than run twice.
                if self.global_step in control.config.get("diagnostic_updates", []) and i + 1 != len(self.dataloaders["train"]):
                    self._diagnose_v3()
                if self.global_step % control.config.get("stop_request_check_updates", 50) == 0:
                    request = control.poll_stop(self.global_step)
                    if request is not None:
                        return self._stop_v3(request)
                if self.global_step >= control.config["max_updates"] and i + 1 != len(self.dataloaders["train"]):
                    raise ValueError("Update cap reached inside an incomplete epoch")

        train_seconds = time.monotonic() - train_started
        self.logs_update({
            "train_epoch_seconds": [train_seconds],
            "train_batches": [train_batches],
            "train_updates_per_second": [train_batches / train_seconds if train_seconds > 0 else 0.0],
            "batch_metrics_example_weighted": [1],
        })

    def val(self):
        self.model.eval()
        if len(self.train_traj_dset) > 0 and self.cfg.has_predictor:
            with torch.no_grad():
                train_rollout_logs = self.openloop_rollout(
                    self.train_traj_dset, mode="train"
                )
                train_rollout_logs = {
                    f"train_{k}": [v] for k, v in train_rollout_logs.items()
                }
                self.logs_update(train_rollout_logs)
                val_rollout_logs = self.openloop_rollout(self.val_traj_dset, mode="val")
                val_rollout_logs = {
                    f"val_{k}": [v] for k, v in val_rollout_logs.items()
                }
                self.logs_update(val_rollout_logs)

        self.accelerator.wait_for_everyone()
        for i, data in enumerate(
            tqdm(self.dataloaders["valid"], desc=f"Epoch {self.epoch} Valid")
        ):
            obs, act, state, index = data if getattr(self, "return_index", False) else (*data, None)
            plot = i == 0
            self.model.eval()
            z_out, visual_out, visual_reconstructed, loss, loss_components = self.model(
                obs, act, **({"index": index} if index is not None else {})
            )

            loss = self.accelerator.gather_for_metrics(loss).mean()

            loss_components = self.accelerator.gather_for_metrics(loss_components)
            loss_components = {
                key: value.mean().item() for key, value in loss_components.items()
            }

            if self.cfg.has_decoder and plot:
                # only eval images when plotting due to speed
                if self.cfg.has_predictor:
                    z_obs_out, z_act_out = self.model.separate_emb(z_out)
                    z_gt = self.model.encode_obs_linked(obs)  # linked, to match z_obs_out
                    z_tgt = slice_trajdict_with_t(z_gt, start_idx=self.model.num_pred)

                    state_tgt = state[:, -self.model.num_hist :]  # (b, num_hist, dim)
                    err_logs = self.err_eval(z_obs_out, z_tgt)

                    err_logs = self.accelerator.gather_for_metrics(err_logs)
                    err_logs = {
                        key: value.mean().item() for key, value in err_logs.items()
                    }
                    err_logs = {f"val_{k}": [v] for k, v in err_logs.items()}

                    self.logs_update(err_logs)

                if visual_out is not None:
                    for t in range(
                        self.cfg.num_hist, self.cfg.num_hist + self.cfg.num_pred
                    ):
                        img_pred_scores = eval_images(
                            visual_out[:, t - self.cfg.num_pred], obs["visual"][:, t]
                        )
                        img_pred_scores = self.accelerator.gather_for_metrics(
                            img_pred_scores
                        )
                        img_pred_scores = {
                            f"val_img_{k}_pred": [v.mean().item()]
                            for k, v in img_pred_scores.items()
                        }
                        self.logs_update(img_pred_scores)

                if visual_reconstructed is not None:
                    for t in range(obs["visual"].shape[1]):
                        img_reconstruction_scores = eval_images(
                            visual_reconstructed[:, t], obs["visual"][:, t]
                        )
                        img_reconstruction_scores = self.accelerator.gather_for_metrics(
                            img_reconstruction_scores
                        )
                        img_reconstruction_scores = {
                            f"val_img_{k}_reconstructed": [v.mean().item()]
                            for k, v in img_reconstruction_scores.items()
                        }
                        self.logs_update(img_reconstruction_scores)

                self.plot_samples(
                    obs["visual"],
                    visual_out,
                    visual_reconstructed,
                    self.epoch,
                    batch=i,
                    num_samples=self.num_reconstruct_samples,
                    phase="valid",
                )
            loss_components = {f"val_{k}": [v] for k, v in loss_components.items()}
            self.logs_update(loss_components, weight=obs["visual"].shape[0])

    def openloop_rollout(
        self, dset, num_rollout=10, rand_start_end=True, min_horizon=2, mode="train"
    ):
        np.random.seed(self.cfg.training.seed)
        min_horizon = min_horizon + self.cfg.num_hist
        plotting_dir = f"rollout_plots/e{self.epoch}_rollout"
        if self.accelerator.is_main_process:
            os.makedirs(plotting_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()
        logs = {}

        # rollout with both num_hist and 1 frame as context
        num_past = [(self.cfg.num_hist, ""), (1, "_1framestart")]

        # sample traj
        for idx in range(num_rollout):
            valid_traj = False
            while not valid_traj:
                traj_idx = np.random.randint(0, len(dset))
                obs, act, state, _ = dset[traj_idx]
                act = act.to(self.device)
                if rand_start_end:
                    if obs["visual"].shape[0] > min_horizon * self.cfg.frameskip + 1:
                        start = np.random.randint(
                            0,
                            obs["visual"].shape[0] - min_horizon * self.cfg.frameskip - 1,
                        )
                    else:
                        start = 0
                    max_horizon = (obs["visual"].shape[0] - start - 1) // self.cfg.frameskip
                    if max_horizon > min_horizon:
                        valid_traj = True
                        horizon = np.random.randint(min_horizon, max_horizon + 1)
                else:
                    valid_traj = True
                    start = 0
                    horizon = (obs["visual"].shape[0] - 1) // self.cfg.frameskip

            for k in obs.keys():
                obs[k] = obs[k][
                    start : 
                    start + horizon * self.cfg.frameskip + 1 : 
                    self.cfg.frameskip
                ]
            act = act[start : start + horizon * self.cfg.frameskip]
            act = rearrange(act, "(h f) d -> h (f d)", f=self.cfg.frameskip)

            obs_g = {}
            for k in obs.keys():
                obs_g[k] = obs[k][-1].unsqueeze(0).unsqueeze(0).to(self.device)
            z_g = self.model.encode_obs_linked(obs_g)  # linked, to match the rollout space
            actions = act.unsqueeze(0)

            for past in num_past:
                n_past, postfix = past

                obs_0 = {}
                for k in obs.keys():
                    obs_0[k] = (
                        obs[k][:n_past].unsqueeze(0).to(self.device)
                    )  # unsqueeze for batch, (b, t, c, h, w)

                z_obses, z = self.model.rollout(obs_0, actions)
                z_obs_last = slice_trajdict_with_t(z_obses, start_idx=-1, end_idx=None)
                div_loss = self.err_eval_single(z_obs_last, z_g)

                for k in div_loss.keys():
                    log_key = f"z_{k}_err_rollout{postfix}"
                    if log_key in logs:
                        logs[f"z_{k}_err_rollout{postfix}"].append(
                            div_loss[k]
                        )
                    else:
                        logs[f"z_{k}_err_rollout{postfix}"] = [
                            div_loss[k]
                        ]

                if self.cfg.has_decoder:
                    visuals = self.model.decode_obs(z_obses)[0]["visual"]
                    imgs = torch.cat([obs["visual"], visuals[0].cpu()], dim=0)
                    self.plot_imgs(
                        imgs,
                        obs["visual"].shape[0],
                        f"{plotting_dir}/e{self.epoch}_{mode}_{idx}{postfix}.png",
                    )
        logs = {
            key: sum(values) / len(values) for key, values in logs.items() if values
        }
        return logs

    def logs_update(self, logs, weight=1):
        """Weight scalar entries without changing their within-batch estimator.

        Main batch summaries use their example count. Rollout, timing and plot
        callers keep the default reduction. A weighted batch variance or
        regularizer remains a mean of batch statistics, not a pooled estimate.
        """
        try:
            weight = _metric_scalar(weight)
            valid_weight = not isinstance(weight, bool) and np.isfinite(float(weight)) and weight > 0
        except (TypeError, ValueError, RuntimeError, OverflowError):
            valid_weight = False
        if not valid_weight:
            raise ValueError("Metric weight must be a positive finite numeric scalar")
        for key, values in logs.items():
            # Rollout metrics arrive as lists containing scalar tensors, unlike
            # the already converted batch losses. Never retain their tensors.
            values = [_metric_scalar(value) for value in values]
            length = len(values)
            count, total = self.epoch_log.get(key, (0, 0.0))
            self.epoch_log[key] = (
                count + length * weight,
                total + sum(values) * weight,
            )

    def logs_flash(self, step):
        epoch_log = OrderedDict()
        for key, value in self.epoch_log.items():
            count, sum = value
            to_log = sum / count
            epoch_log[key] = to_log
        epoch_log["epoch"] = step
        log.info(f"Epoch {self.epoch}  Training loss: {epoch_log['train_loss']:.4f}  \
                Validation loss: {epoch_log['val_loss']:.4f}")

        if self.accelerator.is_main_process:
            if "update_mask" in self.cfg:
                self.logs_save(epoch_log)
            self.wandb_run.log(epoch_log)
        self.epoch_log = OrderedDict()

    def logs_save(self, record):
        """Retain exact local metrics even when offline tracker summaries omit them."""
        if not self.accelerator.is_main_process:
            return
        record = {key: _metric_scalar(value) for key, value in record.items()}
        if self.device.type == "cuda":
            # Peaks cover this process since startup, including validation.
            record["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            record["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        serialized = json.dumps(record, allow_nan=False)
        with open("metrics.jsonl", "a") as metrics_file:
            metrics_file.write(serialized + "\n")

    def plot_samples(
        self,
        gt_imgs,
        pred_imgs,
        reconstructed_gt_imgs,
        epoch,
        batch,
        num_samples=2,
        phase="train",
    ):
        """
        input:  gt_imgs, reconstructed_gt_imgs: (b, num_hist + num_pred, 3, img_size, img_size)
                pred_imgs: (b, num_hist, 3, img_size, img_size)
        output:   imgs: (b, num_frames, 3, img_size, img_size)
        """
        num_frames = gt_imgs.shape[1]
        # sample num_samples images
        gt_imgs, pred_imgs, reconstructed_gt_imgs = sample_tensors(
            [gt_imgs, pred_imgs, reconstructed_gt_imgs],
            num_samples,
            indices=list(range(num_samples))[: gt_imgs.shape[0]],
        )

        num_samples = min(num_samples, gt_imgs.shape[0])

        # fill in blank images for frameskips
        if pred_imgs is not None:
            pred_imgs = torch.cat(
                (
                    torch.full(
                        (num_samples, self.model.num_pred, *pred_imgs.shape[2:]),
                        -1,
                        device=self.device,
                    ),
                    pred_imgs,
                ),
                dim=1,
            )
        else:
            pred_imgs = torch.full(gt_imgs.shape, -1, device=self.device)

        pred_imgs = rearrange(pred_imgs, "b t c h w -> (b t) c h w")
        gt_imgs = rearrange(gt_imgs, "b t c h w -> (b t) c h w")
        reconstructed_gt_imgs = rearrange(
            reconstructed_gt_imgs, "b t c h w -> (b t) c h w"
        )
        imgs = torch.cat([gt_imgs, pred_imgs, reconstructed_gt_imgs], dim=0)

        if self.accelerator.is_main_process:
            os.makedirs(phase, exist_ok=True)
        self.accelerator.wait_for_everyone()

        self.plot_imgs(
            imgs,
            num_columns=num_samples * num_frames,
            img_name=f"{phase}/{phase}_e{str(epoch).zfill(5)}_b{batch}.png",
        )

    def plot_imgs(self, imgs, num_columns, img_name):
        utils.save_image(
            imgs,
            img_name,
            nrow=num_columns,
            normalize=True,
            value_range=(-1, 1),
        )


@hydra.main(config_path="conf", config_name="train")
def main(cfg: OmegaConf):
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
