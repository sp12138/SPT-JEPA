import math

import torch
import torch.nn as nn
from torchvision import transforms
from einops import rearrange, repeat


class VWorldModel(nn.Module):
    def __init__(
        self,
        image_size,  # 224
        num_hist,
        num_pred,
        encoder,
        proprio_encoder,
        action_encoder,
        decoder,
        predictor,
        proprio_dim=0,
        action_dim=0,
        concat_dim=0,
        num_action_repeat=7,
        num_proprio_repeat=7,
        train_encoder=True,
        train_predictor=False,
        train_decoder=True,
        action_conditioning="concat",  # "concat" (DINO-WM) or "adaln" (LeWM)
        regularizer=None,
        reg_weight=0.0,  # weight on the regularizer term
        detach_target=True,
        link=None,
        lamb_var=0.0,
        lamb_cov=0.0,
        lamb_decode=1.0,
        var_space="u",
        residual=False,  # IS-ΔWM: z_{t+1} = z_t + h(predictor), dense z, link on the step
        z_regularizer=None,  # independent state RDMReg or CF-SIGReg
        z_reg_weight=0.0,
        slow_weight=0.0,  # variance-normalized slowness on the last slow_fraction of channels (Ren et al. 2026, Eq. 2)
        slow_fraction=0.125,
        pred_loss="mse",  # "abs": smooth absolute prediction error
        pred_abs_eps=0.01,
        pred_abs_eps_start=None,   # anneal the smoothing width from this value to pred_abs_eps ...
        pred_abs_eps_steps=0,      # ... geometrically over this many training forward passes
        move_weight=0.0,  # rho: weight of the smooth absolute predicted change (residual mode)
        update_l1_weight=0.0,
        mask_weight=0.0,
        update_reg_input="final",  # raw/final update, encoded state, or observed difference
        update_reg_scale=1.0,  # fixed training-calibrated update scale, never fitted per batch
        update_reg_target_link=None,  # independent fixed RDMReg target; None preserves legacy linking
        mask_cost_mode="expected_l0",
        mask_target_activity=None,
        sstab=None,  # sparse-stabilization terms (models/sparse_stabilization.py); None = off
    ):
        super().__init__()
        self.num_hist = num_hist
        self.num_pred = num_pred
        self.encoder = encoder
        self.proprio_encoder = proprio_encoder
        self.action_encoder = action_encoder
        self.decoder = decoder  # decoder could be None
        self.predictor = predictor  # predictor could be None
        self.train_encoder = train_encoder
        self.train_predictor = train_predictor
        self.train_decoder = train_decoder
        self.action_conditioning = action_conditioning
        assert action_conditioning in ("concat", "adaln"), (
            f"action_conditioning {action_conditioning} not supported."
        )
        self.regularizer = regularizer
        self.reg_weight = reg_weight
        self.detach_target = detach_target
        self.link = link
        self.lamb_var = lamb_var
        self.lamb_cov = lamb_cov
        self.lamb_decode = lamb_decode
        self.var_space = var_space
        self.residual = residual
        assert not residual or action_conditioning == "adaln", "residual requires adaln conditioning"
        self.z_regularizer = z_regularizer
        self.z_reg_weight = z_reg_weight
        self.slow_weight = slow_weight
        self.slow_fraction = slow_fraction
        if pred_loss not in ("mse", "abs"):
            raise ValueError(f"pred_loss must be mse or abs, got {pred_loss}")
        if move_weight > 0 and not residual:
            raise ValueError("move_weight requires residual=true")
        self.pred_loss = pred_loss
        self.pred_abs_eps = pred_abs_eps
        self.pred_abs_eps_start = pred_abs_eps_start
        self.pred_abs_eps_steps = pred_abs_eps_steps
        self.register_buffer("pred_abs_updates", torch.zeros((), dtype=torch.long), persistent=False)
        self.move_weight = move_weight
        if update_reg_input not in ("raw", "final", "state", "actual"):
            raise ValueError("update_reg_input must be raw or final, state or actual")
        if update_reg_input in ("raw", "actual") and not residual:
            raise ValueError(f"update_reg_input={update_reg_input} requires residual=true")
        try:
            update_reg_scale = float(update_reg_scale)
        except (TypeError, ValueError) as error:
            raise ValueError("update_reg_scale must be finite and positive") from error
        if not math.isfinite(update_reg_scale) or update_reg_scale <= 0:
            raise ValueError("update_reg_scale must be finite and positive")
        if (update_reg_input == "state" or not residual) and update_reg_scale != 1.0:
            raise ValueError("a non-unit update_reg_scale cannot scale the state regularizer")
        self.update_reg_input = update_reg_input
        self.update_reg_scale = update_reg_scale
        if update_reg_target_link is not None:
            if not residual:
                raise ValueError("update_reg_target_link requires residual=true")
            if regularizer is None or not hasattr(regularizer, "reg_loss"):
                raise ValueError("update_reg_target_link requires an update RDMReg")
            if update_reg_input == "state":
                raise ValueError("update_reg_target_link cannot change a state target")
            if any(parameter.requires_grad for parameter in update_reg_target_link.parameters()):
                raise ValueError("update_reg_target_link must be fixed, with no trainable parameters")
        self.update_reg_target_link = update_reg_target_link
        if update_l1_weight < 0 or mask_weight < 0:
            raise ValueError("update_l1_weight and mask_weight must be nonnegative")
        base_predictor = getattr(predictor, "module", predictor)
        self.has_update_mask = getattr(base_predictor, "supports_update_aux", False)
        if (self.has_update_mask or update_l1_weight > 0 or mask_weight > 0) and not residual:
            raise ValueError("update masks and update penalties require residual=true")
        if self.has_update_mask and getattr(link, "kind", "identity") != "identity":
            raise ValueError("learned update masks require an identity link")
        if mask_weight > 0 and not self.has_update_mask:
            raise ValueError("mask_weight > 0 requires a learned update mask")
        self.update_l1_weight = update_l1_weight
        self.mask_weight = mask_weight
        if mask_cost_mode not in ("expected_l0", "target_activity"):
            raise ValueError("mask_cost_mode must be expected_l0 or target_activity")
        if mask_cost_mode == "target_activity":
            if not self.has_update_mask or base_predictor.gate.gate_type != "hard_concrete":
                raise ValueError("target_activity requires a hard-concrete update mask")
            try:
                mask_target_activity = float(mask_target_activity)
            except (TypeError, ValueError) as error:
                raise ValueError("mask_target_activity must be in (0, 1]") from error
            if not 0 < mask_target_activity <= 1:
                raise ValueError("mask_target_activity must be in (0, 1]")
        elif mask_target_activity is not None:
            raise ValueError("mask_target_activity requires mask_cost_mode=target_activity")
        if self.has_update_mask and base_predictor.gate.gate_type in ("topk", "random_topk") and mask_weight > 0:
            raise ValueError("exact-budget masks do not use a mask penalty")
        self.mask_cost_mode = mask_cost_mode
        self.mask_target_activity = mask_target_activity
        self.sstab = None
        if sstab is not None:
            from models.sparse_stabilization import SparseStabilization
            self.sstab = SparseStabilization(**dict(sstab))
            if self.sstab.spike_slab and (not residual or not getattr(base_predictor, "spike_slab", False)):
                raise ValueError("prediction_loss=spike_slab requires residual=true and a SparseStepPredictor")
            if self.sstab.lam_inv > 0 and getattr(base_predictor, "inverse_head", None) is None:
                raise ValueError("lam_inv > 0 requires a SparseStepPredictor with an inverse head")
        if self.has_update_mask and self._usage_gate() is not None:
            raise ValueError("a code usage gate cannot be combined with a learned update mask")
        self.num_action_repeat = num_action_repeat
        self.num_proprio_repeat = num_proprio_repeat
        self.proprio_dim = proprio_dim * num_proprio_repeat
        self.action_dim = action_dim * num_action_repeat
        base_encoder = (
            encoder.module
            if isinstance(encoder, nn.parallel.DistributedDataParallel)
            else encoder
        )
        self.emb_dim = base_encoder.emb_dim + (self.action_dim + self.proprio_dim) * (concat_dim) # Not used

        print(f"num_action_repeat: {self.num_action_repeat}")
        print(f"num_proprio_repeat: {self.num_proprio_repeat}")
        print(f"proprio encoder: {proprio_encoder}")
        print(f"action encoder: {action_encoder}")
        print(f"proprio_dim: {proprio_dim}, after repeat: {self.proprio_dim}")
        print(f"action_dim: {action_dim}, after repeat: {self.action_dim}")
        print(f"emb_dim: {self.emb_dim}")

        self.concat_dim = concat_dim # 0 or 1
        assert concat_dim == 0 or concat_dim == 1, f"concat_dim {concat_dim} not supported."
        print("Model emb_dim: ", self.emb_dim)

        if "dino" in base_encoder.name:
            decoder_scale = 16  # from vqvae
            num_side_patches = image_size // decoder_scale
            self.encoder_image_size = num_side_patches * base_encoder.patch_size
            self.encoder_transform = transforms.Compose(
                [transforms.Resize(self.encoder_image_size)]
            )
        else:
            # set self.encoder_transform to identity transform
            self.encoder_transform = lambda x: x

        self.decoder_criterion = nn.MSELoss()
        self.decoder_latent_loss_weight = 0.25
        self.emb_criterion = nn.MSELoss()

    def train(self, mode=True):
        super().train(mode)
        if self.train_encoder:
            self.encoder.train(mode)
        if self.predictor is not None and self.train_predictor:
            self.predictor.train(mode)
        self.proprio_encoder.train(mode)
        self.action_encoder.train(mode)
        if self.decoder is not None and self.train_decoder:
            self.decoder.train(mode)

    def eval(self):
        super().eval()
        self.encoder.eval()
        if self.predictor is not None:
            self.predictor.eval()
        self.proprio_encoder.eval()
        self.action_encoder.eval()
        if self.decoder is not None:
            self.decoder.eval()

    def encode(self, obs, act): 
        """
        input :  obs (dict): "visual", "proprio", (b, num_frames, 3, img_size, img_size) 
        output:    z (tensor): (b, num_frames, num_patches, emb_dim)
        """
        z_dct = self.encode_obs(obs)
        act_emb = self.encode_act(act)
        if self.concat_dim == 0:
            z = torch.cat(
                    [z_dct['visual'], z_dct['proprio'].unsqueeze(2), act_emb.unsqueeze(2)], dim=2 # add as an extra token
                )  # (b, num_frames, num_patches + 2, dim)
        if self.concat_dim == 1:
            proprio_tiled = repeat(z_dct['proprio'].unsqueeze(2), "b t 1 a -> b t f a", f=z_dct['visual'].shape[2])
            proprio_repeated = proprio_tiled.repeat(1, 1, 1, self.num_proprio_repeat)
            act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=z_dct['visual'].shape[2])
            act_repeated = act_tiled.repeat(1, 1, 1, self.num_action_repeat)
            z = torch.cat(
                [z_dct['visual'], proprio_repeated, act_repeated], dim=3
            )  # (b, num_frames, num_patches, dim + action_dim)
        return z
    
    def encode_act(self, act):
        act = self.action_encoder(act) # (b, num_frames, action_emb_dim)
        return act
    
    def encode_proprio(self, proprio):
        proprio = self.proprio_encoder(proprio)
        return proprio

    def _usage_gate(self):
        """The encoder's per-number usage gate (sparse stabilization), or None."""
        return getattr(getattr(self.encoder, "module", self.encoder), "usage_gate", None)

    def _mask_closed(self, step):
        """Zero the predicted step of numbers whose usage gate is closed: those numbers are constant
        zeros of the code, so no prediction may move them. Training uses the gate sample of the current
        forward (drawn in encode_obs), evaluation the deterministic gate. Identity without a gate."""
        gate = self._usage_gate()
        if gate is None:
            return step
        sample = getattr(self, "_last_usage_gate", None)
        mask = (sample > 0) if self.training and sample is not None else gate.open_mask()
        return step * mask.to(step.dtype)

    def encode_obs(self, obs):
        """
        input : obs (dict): "visual", "proprio" (b, t, 3, img_size, img_size)
        output:   z (dict): "visual", "proprio" (b, t, num_patches, encoder_emb_dim)
        """
        visual = obs['visual']
        b = visual.shape[0]
        visual = rearrange(visual, "b t ... -> (b t) ...")
        visual = self.encoder_transform(visual)
        visual_embs = self.encoder.forward(visual)
        visual_embs = rearrange(visual_embs, "(b t) p d -> b t p d", b=b)
        usage_gate = self._usage_gate()
        if usage_gate is not None:
            # One gate sample per call, shared by every frame: gating never creates a change.
            self._last_usage_gate = usage_gate.sample()
            visual_embs = visual_embs * self._last_usage_gate

        if self.action_conditioning == "adaln":
            return {"visual": visual_embs}

        proprio = obs['proprio']
        proprio_emb = self.encode_proprio(proprio)
        return {"visual": visual_embs, "proprio": proprio_emb}

    def predict(self, z, act_emb=None, return_aux=False):  # in embedding space
        """
        input : z: (b, num_hist, num_patches, emb_dim)
                act_emb: (b, num_hist, act_emb_dim), only for adaln conditioning
        output: z: (b, num_hist, num_patches, emb_dim)
        """
        if self.action_conditioning == "adaln":
            if return_aux:
                if self.has_update_mask:
                    return self.predictor(z, act_emb, return_aux=True)
                return self._mask_closed(self.predictor(z, act_emb)), {}
            return self._mask_closed(self.predictor(z, act_emb))  # (b, num_hist, p, d) pre-link


        T = z.shape[1]
        # reshape to a batch of windows of inputs
        z = rearrange(z, "b t p d -> b (t p) d")
        # (b, num_hist * num_patches per img, emb_dim)
        z = self.predictor(z)
        z = rearrange(z, "b (t p) d -> b t p d", t=T)
        return z

    def decode(self, z):
        """
        input :   z: (b, num_frames, num_patches, emb_dim)
        output: obs: (b, num_frames, 3, img_size, img_size)
        """
        z_obs, z_act = self.separate_emb(z)
        obs, diff = self.decode_obs(z_obs)
        return obs, diff

    def decode_obs(self, z_obs):
        """
        input :   z: (b, num_frames, num_patches, emb_dim)
        output: obs: (b, num_frames, 3, img_size, img_size)
        """
        b, num_frames, num_patches, emb_dim = z_obs["visual"].shape
        visual, diff = self.decoder(z_obs["visual"])  # (b*num_frames, 3, 224, 224)
        visual = rearrange(visual, "(b t) c h w -> b t c h w", t=num_frames)
        obs = {
            "visual": visual,
            "proprio": z_obs.get("proprio"), # Note: no decoder for proprio for now!
        }
        return obs, diff
    
    def separate_emb(self, z):
        """
        input: z (tensor)
        output: z_obs (dict), z_act (tensor)
        """
        if self.action_conditioning == "adaln":
            return {"visual": z}, None
        if self.concat_dim == 0:
            z_visual, z_proprio, z_act = z[:, :, :-2, :], z[:, :, -2, :], z[:, :, -1, :]
        elif self.concat_dim == 1:
            z_visual, z_proprio, z_act = z[..., :-(self.proprio_dim + self.action_dim)], \
                                         z[..., -(self.proprio_dim + self.action_dim) :-self.action_dim],  \
                                         z[..., -self.action_dim:]
            # remove tiled dimensions
            z_proprio = z_proprio[:, :, 0, : self.proprio_dim // self.num_proprio_repeat]
            z_act = z_act[:, :, 0, : self.action_dim // self.num_action_repeat]
        z_obs = {"visual": z_visual, "proprio": z_proprio}
        return z_obs, z_act

    def _link(self, x):
        """Apply the RDMReg link h(.); identity when no link is configured."""
        return self.link(x) if self.link is not None else x

    def _encode_link(self, u):
        """Link on the encoder output: h(.) by default; identity in residual mode, where z stays
        dense and the link acts on the predicted step instead."""
        return u if self.residual else self._link(u)

    def encode_obs_linked(self, obs):
        """Observation encoded into the LINKED representation space that the predictor,
        rollout, and planning operate in. Identical to encode_obs when no link is set
        (concat / DINO-WM, or identity link) and in residual mode (dense z); applies h(.) to
        the visual embedding otherwise. Use this (not encode_obs) whenever the encoding is
        compared against rollout outputs (planning goal, rollout-divergence metrics) so both
        sides live in the same space. encode_obs stays raw for the training forward, which
        needs the pre-link u (rate loss) and links explicitly."""
        z = self.encode_obs(obs)
        z["visual"] = self._encode_link(z["visual"])
        return z

    def _variance_loss(self, x):
        """VICReg variance hinge on (b, t, p, d): per-dim std over all (b,t,p) samples,
        then mean_d relu(gamma - std_d). Anti-collapse / balance term. On the pre-link u it
        anchors the dense code; on the post-link z it floors the used representation's spread.
        Validated on CIFAR-100 (topk_reg) as the var component of SWD + var + l1."""
        xf = rearrange(x, "b t p d -> (b t p) d")
        std = torch.sqrt(xf.var(dim=0) + 1e-4)
        return torch.relu(self.var_gamma - std).mean()

    def _covariance_loss(self, x):
        """VICReg covariance term on (b, t, p, d): decorrelate the d dims so the code stays
        full-rank (the piece missing from variance-alone, which rank-collapses). Pool (b,t,p)
        as N samples; penalize the off-diagonal of the dxd covariance. NB we divide by d(d-1)
        (a MEAN over the d(d-1) off-diagonal entries), NOT the VICReg-standard /d: the raw sum
        scales as d^2, so /d would grow ~d and (a) dwarf the O(1) variance floor and (b) make
        the term's effective strength width-dependent across the proj_dim sweep. /d(d-1) is O(1)
        and width-invariant, matching _variance_loss."""
        xf = rearrange(x, "b t p d -> (b t p) d")
        xf = xf - xf.mean(dim=0)
        d = xf.shape[-1]
        cov = (xf.T @ xf) / (xf.shape[0] - 1)             # (d, d) sample covariance
        off = cov - torch.diag(torch.diag(cov))
        return (off ** 2).sum() / (d * (d - 1))           # mean of squared off-diagonal covariances

    def _smooth_abs(self, x):
        """sqrt(x^2 + eps^2) - eps: absolute value with a gradient at zero."""
        eps = self.current_abs_eps()
        return (x.pow(2) + eps ** 2).sqrt() - eps

    def current_abs_eps(self):
        start, steps = getattr(self, "pred_abs_eps_start", None), getattr(self, "pred_abs_eps_steps", 0)
        if not start or not steps:
            return self.pred_abs_eps
        frac = min(1.0, float(self.pred_abs_updates) / steps)
        return start * (self.pred_abs_eps / start) ** frac

    @staticmethod
    def slowness_loss(z, fraction):
        """E_t ||b_{t+1} - b_t||^2 / (2 tr Var(b)) on the last `fraction` of the channels of z (b, t, p, d).
        Dividing by the channels' variance means shrinking them cannot lower the term; for one stationary
        channel it equals 1 - lag-1 autocorrelation."""
        k = max(1, round(z.shape[-1] * fraction))
        b = z[..., -k:]
        step = (b[:, 1:] - b[:, :-1]).pow(2).sum(-1).mean()
        trace = rearrange(b, "b t p d -> (b t p) d").var(dim=0).sum()
        return step / (2 * trace).clamp_min(1e-12)

    @staticmethod
    def _regularizer_loss(regularizer, values, link=None):
        """Keep the two estimators' sample axes explicit at one shared boundary."""
        if hasattr(regularizer, "reg_loss"):
            return regularizer.reg_loss(values, link=link)  # (B,T,P,D)
        return regularizer(rearrange(values, "b t p d -> t (b p) d"))

    def _forward_adaln(self, obs, act, index=None):
        """LeWM/RDMReg forward: AR predictor + AdaLN action conditioning, link h(.)
        on encoder & predictor outputs, no stop-grad (configurable), anti-collapse
        regularizer (SIGReg or RDMReg) + optional rate / variance / L1 loss, no decoder.
        Residual mode (IS-ΔWM): z stays dense, the predictor outputs a step
        delta = h(u_pred), z_pred = z_t + delta. The regularizer defaults to the
        applied delta; raw selects the amplitude before masking/linking, state
        selects all encoded frames, and actual selects aligned observed
        differences divided by a fixed scale, with both endpoints attached."""
        loss_components = {}
        u_emb = self.encode_obs(obs)["visual"]  # raw encoder output (b, num_frames, p, d)
        use_gate = self._last_usage_gate if self._usage_gate() is not None else None
        sstab = getattr(self, "sstab", None)
        z_emb = self._encode_link(u_emb)        # linked (raw in residual mode)
        act_emb = self.encode_act(act)          # (b, num_frames, act_emb_dim)

        z_src = z_emb[:, : self.num_hist]       # (b, num_hist, p, d) linked input
        act_src = act_emb[:, : self.num_hist]   # (b, num_hist, act_emb_dim)
        z_tgt = z_emb[:, self.num_pred :]       # (b, num_hist, p, d)

        update_aux = {}
        spike_slab = sstab is not None and sstab.spike_slab
        if spike_slab:
            # Spike-and-slab step: mean mu and change logit per token. The applied step copies tokens
            # with p < 0.5 (the rollout rule); the NLL below, not the MSE, trains it.
            u_pred, change_logit = self.predictor(z_src, act_src, return_change=True)
            mu = self._link(u_pred)
            if use_gate is not None:
                mu = mu * (use_gate > 0)        # closed numbers never change
            delta = mu * (change_logit >= 0).unsqueeze(-1).to(mu.dtype)
            z_pred = z_src + delta
        elif self.residual:
            u_pred, update_aux = self.predict(z_src, act_src, return_aux=True)
            delta = self._link(u_pred)          # sparse step (same link as the SWD target)
            z_pred = z_src + delta              # z_{t+1} = z_t + delta_t
        else:
            u_pred = self.predict(z_src, act_src)   # predictor output (pre-link)
            delta = None
            z_pred = self._link(u_pred)         # linked (SAME link -> tied threshold)

        target = z_tgt.detach() if self.detach_target else z_tgt
        if getattr(self, "pred_loss", "mse") == "abs":
            if self.training and getattr(self, "pred_abs_eps_steps", 0):
                self.pred_abs_updates += 1
            loss_components["abs_eps"] = torch.tensor(self.current_abs_eps(), device=z_pred.device)
            z_loss = self._smooth_abs(z_pred - target).mean()
            with torch.no_grad():
                loss_components["z_mse"] = self.emb_criterion(z_pred, target)
        else:
            z_loss = self.emb_criterion(z_pred, target)

        sstab_out = None
        if sstab is not None:
            base_predictor = getattr(self.predictor, "module", self.predictor)
            sstab_out = sstab.objective(
                z=z_emb, gate=use_gate, gate_module=self._usage_gate(), num_hist=self.num_hist,
                num_pred=self.num_pred, detach_target=self.detach_target,
                mu=mu if spike_slab else None, change_logit=change_logit if spike_slab else None,
                slab_log_sd=getattr(base_predictor, "slab_log_sd", None), act=act, index=index,
                inverse_head=getattr(base_predictor, "inverse_head", None),
            )

        # spike_slab replaces the MSE objective; z_loss is then the copy-rule prediction error (logged)
        loss = z_loss if sstab_out is None or sstab_out[0] is None else sstab_out[0]
        loss_components["z_loss"] = z_loss
        loss_components["z_visual_loss"] = z_loss  # CLS-only: all of z is visual

        loss_components["l0_frac"] = (z_emb != 0).float().mean()

        with torch.no_grad():
            zf = rearrange(z_emb, "b t p d -> (b t p) d")
            loss_components["diag_cov_loss"] = self._covariance_loss(z_emb)
            loss_components["diag_var_perdim"] = zf.var(dim=0).mean()
            step = z_tgt - z_src
            loss_components["step_ms"] = step.pow(2).mean()
            loss_components["state_ms"] = z_emb.pow(2).mean()
            if delta is not None:
                raw_delta = update_aux["raw_update"] if update_aux else u_pred
                loss_components["delta_l0_frac"] = (delta != 0).float().mean()
                loss_components["delta_ms"] = delta.pow(2).mean()
                loss_components["raw_delta_ms"] = raw_delta.pow(2).mean()
                for name, values in (("raw_delta", raw_delta), ("delta", delta), ("step", step)):
                    flattened = rearrange(values, "b t p d -> (b t p) d")
                    loss_components[f"{name}_var_perdim"] = flattened.var(dim=0, unbiased=False).mean()
                active = delta != 0
                loss_components["delta_active_abs_mean"] = delta.abs().sum() / active.sum().clamp_min(1)
                loss_components["delta_negative_frac"] = (delta < 0).float().mean()
                loss_components["step_exact_l0_frac"] = (step != 0).float().mean()
                # Shared effective-support diagnostic in raw latent-coordinate
                # units, including arms whose continuous updates have no exact zeros.
                loss_components["delta_abs_gt_1e_minus3_frac"] = (delta.abs() > 1e-3).float().mean()
                loss_components["step_abs_gt_1e_minus3_frac"] = (step.abs() > 1e-3).float().mean()
                if delta.shape[1] > 1:
                    loss_components["delta_support_switch_frac"] = (active[:, 1:] != active[:, :-1]).float().mean()
                if getattr(self.link, "kind", None) == "soft_threshold":
                    # active fraction the actual step would have under the same threshold
                    loss_components["step_l0_frac"] = (step.abs() > self.link.theta).float().mean()
                if update_aux:
                    gate = update_aux["gate"]
                    loss_components["mask_mean"] = gate.mean()
                    loss_components["mask_nonzero_frac"] = (gate > 0).float().mean()
                    loss_components["mask_above_half_frac"] = (gate > 0.5).float().mean()
                    loss_components["mask_empty_frac"] = (~(gate > 0).any(dim=-1)).float().mean()
                    if update_aux["hard_concrete"]:
                        loss_components["mask_expected_l0_frac"] = update_aux["gate_cost"].detach()
                    if gate.shape[1] > 1:
                        loss_components["mask_support_switch_frac"] = ((gate[:, 1:] > 0) != (gate[:, :-1] > 0)).float().mean()
                        loss_components["mask_threshold_switch_frac"] = ((gate[:, 1:] > 0.5) != (gate[:, :-1] > 0.5)).float().mean()

        if delta is not None:
            update_l1 = delta.abs().mean()
            loss_components["update_l1"] = update_l1
            if self.update_l1_weight > 0:
                loss = loss + self.update_l1_weight * update_l1
        if update_aux:
            mask_loss = update_aux["gate_cost"]
            if getattr(self, "mask_cost_mode", "expected_l0") == "target_activity":
                # Preserve a separate cost for every token, before reducing the
                # squared distance. Squaring the global mean changes the objective.
                activity = update_aux["gate_expected_activity_per_token"]
                mask_loss = (activity - self.mask_target_activity).square().mean()
            loss_components["mask_loss"] = mask_loss
            if self.mask_weight > 0:
                loss = loss + self.mask_weight * mask_loss

        if self.regularizer is not None and self.reg_weight > 0:
            reg_input = delta if self.residual else z_emb
            if self.update_reg_input == "raw":
                reg_input = update_aux["raw_update"] if update_aux else u_pred
            elif self.update_reg_input == "state":
                reg_input = z_emb
            elif self.update_reg_input == "actual":
                # Do not reuse the diagnostic step computed under no_grad above.
                # No fitted mean or per-batch normalization enters this objective.
                reg_input = z_tgt - z_src
            if self.update_reg_input != "state":
                reg_input = reg_input / getattr(self, "update_reg_scale", 1.0)
            target_link = getattr(self, "update_reg_target_link", None)
            reg_loss = self._regularizer_loss(
                self.regularizer, reg_input,
                link=self.link if target_link is None else target_link,
            )
            loss = loss + self.reg_weight * reg_loss
            loss_components["reg_loss"] = reg_loss
            if self.update_reg_input in ("state", "actual"):
                loss_components[f"{self.update_reg_input}_reg_loss"] = reg_loss
            for key, value in getattr(self.regularizer, "last_terms", {}).items():
                loss_components[f"update_vcm_{key}"] = value

        if self.z_regularizer is not None and self.z_reg_weight > 0:
            # anti-collapse on the code itself (IS-ΔWM: the main regularizer only sees the step).
            # No link: the target is the plain GN_p (target_p=2 -> N(0, I)).
            z_reg_loss = self._regularizer_loss(self.z_regularizer, z_emb)
            loss = loss + self.z_reg_weight * z_reg_loss
            loss_components["z_reg_loss"] = z_reg_loss

        if getattr(self, "move_weight", 0.0) > 0:
            move_loss = self._smooth_abs(delta).mean()
            loss = loss + self.move_weight * move_loss
            loss_components["move_loss"] = move_loss

        if getattr(self, "slow_weight", 0.0) > 0:
            slow_loss = self.slowness_loss(z_emb, self.slow_fraction)
            loss = loss + self.slow_weight * slow_loss
            loss_components["slow_loss"] = slow_loss

        if delta is not None:
            with torch.no_grad():
                # Observed-step health: lag-1 correlation of codes (near 0 = memoryless encoder),
                # fraction of observed coordinates moving more than the link threshold, and the
                # share of each observed step's energy below that threshold (hidden small changes).
                step = z_tgt - z_src
                theta = getattr(self.link, "theta", 0.1)
                step_trace = rearrange(step, "b t p d -> (b t p) d").var(dim=0).sum()
                state_trace = rearrange(z_emb, "b t p d -> (b t p) d").var(dim=0).sum()
                loss_components["implied_lag1_corr"] = 1 - step_trace / (2 * state_trace).clamp_min(1e-12)
                loss_components["step_abs_gt_theta_frac"] = (step.abs() > theta).float().mean()
                small = step.abs() <= theta
                loss_components["step_hidden_energy_share"] = (
                    (step.pow(2) * small).sum() / step.pow(2).sum().clamp_min(1e-12))

        if self.lamb_var > 0:
            if self.var_space == "u":
                var_loss = self._variance_loss(u_emb)
            elif self.var_space == "z":
                var_loss = self._variance_loss(z_emb)
            else:  # "both"
                var_loss = 0.5 * (self._variance_loss(u_emb) + self._variance_loss(z_emb))
            loss = loss + self.lamb_var * var_loss
            loss_components["var_loss"] = var_loss

        if self.lamb_cov > 0:
            cov_loss = self._covariance_loss(z_emb)
            loss = loss + self.lamb_cov * cov_loss
            loss_components["cov_loss"] = cov_loss

        if sstab_out is not None:
            loss = loss + sstab_out[1]
            loss_components.update(sstab_out[2])

        visual_reconstructed = None
        if self.decoder is not None and self.train_decoder:
            z_dec = z_emb.detach()                    # (b, num_frames, p, d), stop-grad
            dec_obs, _ = self.decode_obs({"visual": z_dec, "proprio": None})
            visual_reconstructed = dec_obs["visual"]  # (b, num_frames, 3, H, W)
            decoder_loss = self.decoder_criterion(visual_reconstructed, obs["visual"])
            loss = loss + self.lamb_decode * decoder_loss
            loss_components["decoder_recon_loss"] = decoder_loss

        loss_components["loss"] = loss
        return z_pred, None, visual_reconstructed, loss, loss_components

    def forward(self, obs, act, index=None):
        """
        input:  obs (dict):  "visual", "proprio" (b, num_frames, 3, img_size, img_size)
                act: (b, num_frames, action_dim)
                index: optional (b, 2) [episode id, start frame] per window (NNSpread only)
        output: z_pred: (b, num_hist, num_patches, emb_dim)
                visual_pred: (b, num_hist, 3, img_size, img_size)
                visual_reconstructed: (b, num_frames, 3, img_size, img_size)
        """
        if self.action_conditioning == "adaln":
            return self._forward_adaln(obs, act, index=index)

        loss = 0
        loss_components = {}
        z = self.encode(obs, act)
        z_src = z[:, : self.num_hist, :, :]  # (b, num_hist, num_patches, dim)
        z_tgt = z[:, self.num_pred :, :, :]  # (b, num_hist, num_patches, dim)
        visual_src = obs['visual'][:, : self.num_hist, ...]  # (b, num_hist, 3, img_size, img_size)
        visual_tgt = obs['visual'][:, self.num_pred :, ...]  # (b, num_hist, 3, img_size, img_size)

        if self.predictor is not None:
            z_pred = self.predict(z_src)
            if self.decoder is not None:
                obs_pred, diff_pred = self.decode(
                    z_pred.detach()
                )  # recon loss should only affect decoder
                visual_pred = obs_pred['visual']
                recon_loss_pred = self.decoder_criterion(visual_pred, visual_tgt)
                decoder_loss_pred = (
                    recon_loss_pred + self.decoder_latent_loss_weight * diff_pred
                )
                loss_components["decoder_recon_loss_pred"] = recon_loss_pred
                loss_components["decoder_vq_loss_pred"] = diff_pred
                loss_components["decoder_loss_pred"] = decoder_loss_pred
            else:
                visual_pred = None

            if self.concat_dim == 0:
                z_visual_loss = self.emb_criterion(z_pred[:, :, :-2, :], z_tgt[:, :, :-2, :].detach())
                z_proprio_loss = self.emb_criterion(z_pred[:, :, -2, :], z_tgt[:, :, -2, :].detach())
                z_loss = self.emb_criterion(z_pred[:, :, :-1, :], z_tgt[:, :, :-1, :].detach())
            elif self.concat_dim == 1:
                z_visual_loss = self.emb_criterion(
                    z_pred[:, :, :, :-(self.proprio_dim + self.action_dim)], \
                    z_tgt[:, :, :, :-(self.proprio_dim + self.action_dim)].detach()
                )
                z_proprio_loss = self.emb_criterion(
                    z_pred[:, :, :, -(self.proprio_dim + self.action_dim): -self.action_dim], 
                    z_tgt[:, :, :, -(self.proprio_dim + self.action_dim): -self.action_dim].detach()
                )
                z_loss = self.emb_criterion(
                    z_pred[:, :, :, :-self.action_dim], 
                    z_tgt[:, :, :, :-self.action_dim].detach()
                )

            loss = loss + z_loss
            loss_components["z_loss"] = z_loss
            loss_components["z_visual_loss"] = z_visual_loss
            loss_components["z_proprio_loss"] = z_proprio_loss
        else:
            visual_pred = None
            z_pred = None

        if self.decoder is not None:
            obs_reconstructed, diff_reconstructed = self.decode(
                z.detach()
            )  # recon loss should only affect decoder
            visual_reconstructed = obs_reconstructed["visual"]
            recon_loss_reconstructed = self.decoder_criterion(visual_reconstructed, obs['visual'])
            decoder_loss_reconstructed = (
                recon_loss_reconstructed
                + self.decoder_latent_loss_weight * diff_reconstructed
            )

            loss_components["decoder_recon_loss_reconstructed"] = (
                recon_loss_reconstructed
            )
            loss_components["decoder_vq_loss_reconstructed"] = diff_reconstructed
            loss_components["decoder_loss_reconstructed"] = (
                decoder_loss_reconstructed
            )
            loss = loss + decoder_loss_reconstructed
        else:
            visual_reconstructed = None
        loss_components["loss"] = loss
        return z_pred, visual_pred, visual_reconstructed, loss, loss_components

    def replace_actions_from_z(self, z, act):
        act_emb = self.encode_act(act)
        if self.concat_dim == 0:
            z[:, :, -1, :] = act_emb
        elif self.concat_dim == 1:
            act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=z.shape[2])
            act_repeated = act_tiled.repeat(1, 1, 1, self.num_action_repeat)
            z[..., -self.action_dim:] = act_repeated
        return z


    def _predict_next_adaln(self, emb, act_emb_all):
        """Predict the next frame embedding from the last num_hist frames.
        emb: LINKED (b, L, p, d); act_emb_all: (b, T_total, a). Frame i is conditioned
        on action i (causal: output at frame j predicts frame j+1). Returns the next
        LINKED frame so the autoregression stays in the linked space (matches training).
        Residual mode: emb is dense and the next frame is z_t + h(pred)."""
        L = emb.shape[1]
        h = min(self.num_hist, L)
        emb_win = emb[:, L - h :]  # (b, h, p, d) linked
        act_win = act_emb_all[:, L - h : L]  # (b, h, a)
        pred = self.predictor(emb_win, act_win)  # (b, h, p, d) pre-link; copy rule inside a spike-slab predictor
        if self.residual:
            return emb[:, -1:] + self._mask_closed(self._link(pred[:, -1:]))  # (b, 1, p, d) z_t + delta_t
        return self._mask_closed(self._link(pred[:, -1:]))  # (b, 1, p, d) linked

    def _rollout_adaln(self, obs_0, act):
        act_emb_all = self.encode_act(act)  # (b, T_total, a)
        emb = self._encode_link(self.encode_obs(obs_0)["visual"])  # (b, n, p, d) linked
        while emb.shape[1] < act.shape[1]:
            emb = torch.cat([emb, self._predict_next_adaln(emb, act_emb_all)], dim=1)
        emb = torch.cat([emb, self._predict_next_adaln(emb, act_emb_all)], dim=1)
        z = emb  # (b, T_total + 1, p, d)
        z_obses, _ = self.separate_emb(z)
        return z_obses, z

    def rollout(self, obs_0, act):
        """
        input:  obs_0 (dict): (b, n, 3, img_size, img_size)
                  act: (b, t+n, action_dim)
        output: embeddings of rollout obs
                visuals: (b, t+n+1, 3, img_size, img_size)
                z: (b, t+n+1, num_patches, emb_dim)
        """
        if self.action_conditioning == "adaln":
            return self._rollout_adaln(obs_0, act)

        num_obs_init = obs_0['visual'].shape[1]
        act_0 = act[:, :num_obs_init]
        action = act[:, num_obs_init:] 
        z = self.encode(obs_0, act_0)
        t = 0
        inc = 1
        while t < action.shape[1]:
            z_pred = self.predict(z[:, -self.num_hist :])
            z_new = z_pred[:, -inc:, ...]
            z_new = self.replace_actions_from_z(z_new, action[:, t : t + inc, :])
            z = torch.cat([z, z_new], dim=1)
            t += inc

        z_pred = self.predict(z[:, -self.num_hist :])
        z_new = z_pred[:, -1 :, ...] # take only the next pred
        z = torch.cat([z, z_new], dim=1)
        z_obses, z_acts = self.separate_emb(z)
        return z_obses, z
