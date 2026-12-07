"""Sparsity- and time-aware stabilization terms (optional, every weight defaults to off).

Modules owned by checkpointed parents, so no new checkpoint key is needed:
  - TokenReadout        : K learned queries, ordinary cross-attention over ViT patch tokens (in ViTEncoder)
  - UsageGate           : static hard-concrete on/off gate per code number (in ViTEncoder; applied by
                          VWorldModel.encode_obs so the training sample is shared by every frame)
  - SparseStepPredictor : wraps the predictor with the per-token change probability, the slab scale and
                          the optional inverse-dynamics head (saved and optimized as the predictor)
Param-free, owned by VWorldModel and rebuilt from the `sstab` config node:
  - SparseStabilization : global scale, change price, usage rent, spike-and-slab NLL, NNSpread, gated
                          per-unit SWD/SIGReg, TC-SIGReg, preset-rate controls, inverse-dynamics loss.

Every loss below sees the code divided by ONE scalar per batch (RMS over batch, time, units and dims),
attached to the graph, so no loss is won by shrinking or inflating the code. Rollout and planning stay in
the unscaled space, where the copy rule z_next = z + 1[p >= 0.5] * mu needs no scale.
"""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from models.infojepa_modules import MLP, FeedForward, RDMReg, SIGReg, AGG_PATTERNS
from models.update_mask import CoordinateGate

LOG_2PI = math.log(2 * math.pi)


class TokenReadout(nn.Module):
    """K learned queries read the patch tokens with ordinary multi-head cross-attention.

    The softmax runs over patches for each query (no slot-attention competition across queries), so
    several queries may read the same patch. One cross-attention plus one feed-forward block, pre-norm.
    tokens (N, P, dim) -> (N, K, dim)."""

    def __init__(self, dim, num_tokens, heads=6, dim_head=64, mlp_dim=None):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.num_tokens = num_tokens
        # LayerNorm(q) makes the query scale irrelevant to attention; 0.02 matches the ViT embeddings
        self.queries = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, 2 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim)
        self.mlp = FeedForward(dim, mlp_dim or 4 * dim)

    def forward(self, tokens):
        q = self.queries.expand(tokens.shape[0], -1, -1)
        k, v = self.to_kv(self.norm_kv(tokens)).chunk(2, dim=-1)
        q, k, v = (rearrange(x, "n l (h d) -> n h l d", h=self.heads) for x in (self.to_q(self.norm_q(q)), k, v))
        out = rearrange(F.scaled_dot_product_attention(q, k, v), "n h l d -> n l (h d)")
        x = self.queries + self.to_out(out)
        return x + self.mlp(x)


class UsageGate(CoordinateGate):
    """Static hard-concrete gate with one logit per code number (num_tokens * token_dim).

    Training draws one sample per forward call, shared by every frame and example, so the gate never
    creates a change between frames. Evaluation is the deterministic stretched sigmoid of the parent
    class. The rent is the analytic expected number of nonzero gates (expected L0)."""

    def __init__(self, num_tokens, token_dim, init_active=0.99, temperature=2.0 / 3.0, lower=-0.1, upper=1.1):
        super().__init__(num_tokens * token_dim, 1, mode="static", gate_type="hard_concrete", hidden_dim=1,
                         init_active=init_active, temperature=temperature, lower=lower, upper=upper)
        self.num_tokens = num_tokens
        self.token_dim = token_dim

    def sample(self):
        """(num_tokens, token_dim) gate: a fresh sample in training, deterministic in eval."""
        gate, _ = super().forward(self.log_alpha, None)
        return gate.view(self.num_tokens, self.token_dim)

    def open_probability(self):
        """P(gate != 0) per number, (num_tokens, token_dim); its sum is the expected L0 count."""
        shift = self.temperature * math.log(-self.lower / self.upper)
        return (self.log_alpha - shift).sigmoid().view(self.num_tokens, self.token_dim)

    @torch.no_grad()
    def open_mask(self):
        """Numbers whose deterministic (evaluation) gate is nonzero."""
        gate = (self.log_alpha.sigmoid() * (self.upper - self.lower) + self.lower).clamp(0, 1)
        return (gate > 0).view(self.num_tokens, self.token_dim)


class SparseStepPredictor(nn.Module):
    """Predictor wrapper for the spike-and-slab step and the inverse-dynamics auxiliary.

    forward(state, action)                     -> pre-link step with the copy rule, u * 1[p >= 0.5]
    forward(state, action, return_change=True) -> (u, change_logit (B, T, P))
    The change logit is a linear head on the predictor's last hidden features (the input of its
    `output_proj`), not on the step itself: a linear function of a signed step cannot tell "changed"
    from "unchanged". `slab_log_sd` is one learned log scale per token position. With spike_slab off the
    wrapper is a pass-through that only owns the inverse-dynamics head."""

    supports_update_aux = False

    def __init__(self, predictor, state_dim, num_tokens, action_dim, spike_slab=False, change_prob_init=0.5,
                 slab_sd_init=1.0, inverse_dynamics=False, inverse_hidden=512):
        super().__init__()
        if spike_slab and not hasattr(predictor, "output_proj"):
            raise ValueError("spike_slab needs a predictor with an output_proj head (ARPredictor)")
        if not 0 < change_prob_init < 1 or slab_sd_init <= 0:
            raise ValueError("change_prob_init must be in (0, 1) and slab_sd_init positive")
        self.predictor = predictor
        self.spike_slab = spike_slab
        self.change_prob_init = change_prob_init
        self.slab_sd_init = slab_sd_init
        self.change_head = None
        self.slab_log_sd = None
        self.inverse_head = None
        # Heads are built on CPU before accelerator.prepare; keep the shared RNG stream untouched.
        with torch.random.fork_rng(devices=[]):
            if spike_slab:
                hidden = predictor.output_proj.net[0].in_features
                self.change_head = nn.Linear(hidden, 1)
                self.slab_log_sd = nn.Parameter(torch.zeros(num_tokens))
            if inverse_dynamics:
                self.inverse_head = MLP(2 * num_tokens * state_dim, inverse_hidden, action_dim, norm_fn=nn.LayerNorm)
        self.reset_heads_()

    @torch.no_grad()
    def reset_heads_(self):
        """Deliberate head inits, re-applied after muP: constant p = change_prob_init and sd = slab_sd_init
        at the start, and a zero action readout (the inverse head is a finite-dim output weight)."""
        if self.change_head is not None:
            nn.init.zeros_(self.change_head.weight)
            nn.init.constant_(self.change_head.bias, math.log(self.change_prob_init / (1 - self.change_prob_init)))
            self.slab_log_sd.fill_(math.log(self.slab_sd_init))
        if self.inverse_head is not None:
            nn.init.zeros_(self.inverse_head.net[-1].weight)
            nn.init.zeros_(self.inverse_head.net[-1].bias)

    def forward(self, state, action, return_change=False):
        if not self.spike_slab:
            if return_change:
                raise ValueError("return_change requires spike_slab=True")
            return self.predictor(state, action)
        captured = []
        handle = self.predictor.output_proj.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            u = self.predictor(state, action)
        finally:
            handle.remove()
        hidden = captured[0].view(*u.shape[:-1], -1)
        logit = self.change_head(hidden).squeeze(-1)  # (B, T, P)
        if return_change:
            return u, logit
        return u * (logit >= 0).unsqueeze(-1).to(u.dtype)


def build_step_predictor(predictor, sstab, state_dim, num_tokens, action_dim):
    """Wrap `predictor` when the sstab config needs the spike-and-slab head or inverse dynamics."""
    if sstab is None:
        return predictor
    spike_slab = sstab.get("prediction_loss", "mse") == "spike_slab"
    inverse = sstab.get("lam_inv", 0.0) > 0
    if not (spike_slab or inverse):
        return predictor
    return SparseStepPredictor(
        predictor, state_dim=state_dim, num_tokens=num_tokens, action_dim=action_dim, spike_slab=spike_slab,
        change_prob_init=sstab.get("change_prob_init", 0.5), slab_sd_init=sstab.get("slab_sd_init", 1.0),
        inverse_dynamics=inverse, inverse_hidden=sstab.get("inv_hidden", 512),
    )


def validate_step_predictor(predictor, sstab):
    """Reject resuming a pickled predictor whose heads differ from the declared sstab config."""
    predictor = getattr(predictor, "module", predictor)
    wrapped = isinstance(predictor, SparseStepPredictor)
    spike_slab = sstab is not None and sstab.get("prediction_loss", "mse") == "spike_slab"
    inverse = sstab is not None and sstab.get("lam_inv", 0.0) > 0
    has_spike = wrapped and predictor.spike_slab
    has_inverse = wrapped and predictor.inverse_head is not None
    if (spike_slab, inverse) != (has_spike, has_inverse):
        raise ValueError("saved predictor heads do not match the sstab config; use a fresh run directory "
                         f"(spike_slab: checkpoint={has_spike}, config={spike_slab}; "
                         f"inverse: checkpoint={has_inverse}, config={inverse})")


def spread_log_weights(episode, time, tau, w_cross):
    """(N, N) log candidate weights for NNSpread over frames with episode ids and raw frame times.

    0 for frames of the same episode at least tau apart, log(w_cross) for other episodes, -inf for the
    frame itself, for same-episode frames closer than tau, and for the same frame of the same episode
    seen through two overlapping windows (an identical image is not a negative even when tau = 0)."""
    same = episode[:, None] == episode[None, :]
    dt = (time[:, None] - time[None, :]).abs()
    cross = math.log(w_cross) if w_cross > 0 else float("-inf")
    logw = torch.where(same, torch.zeros((), device=episode.device),
                       torch.full((), cross, device=episode.device))
    logw = logw.masked_fill(same & ((dt < tau) | (dt == 0)), float("-inf"))
    return logw.fill_diagonal_(float("-inf"))


def _pairwise_sq_dist(x):
    """Squared Euclidean distances over the last axis, (..., N, D) -> (..., N, N). Smooth at zero,
    unlike the gradient of torch.cdist on the diagonal."""
    sq = x.pow(2).sum(-1)
    return (sq[..., :, None] + sq[..., None, :] - 2 * x @ x.transpose(-1, -2)).clamp_min(0)


def nn_spread(x, logw, bandwidth, mode="soft", numbers=None, form="kde", delta=math.exp(-4.5)):
    """Spread each frame away from its look-alikes among the allowed candidates (finite logw).

    x: (N, D) whole codes, or (P, N, D) per position. Returns (loss, stats). Minimizing the loss spreads
    situations apart. Rows with no candidate are excluded from the mean. `numbers` (a scalar, or (P, 1, 1)
    per position) turns the summed squared distance into a mean per number, so the bandwidth is a
    per-number resolution that does not depend on the code width; None keeps the sum.
    form:
      kde        log sum_j w_ij exp(-d2_ij / 2 bw^2) (soft nearest look-alike; mode=hard takes the max).
                 Once neighbors are farther than bw this is about -d2_nn / 2 bw^2, an unbounded reward
                 for distance itself, which favors dense codes that use every dimension.
      kde_floor  log(delta + the same density): the reward stops once look-alikes are resolved,
                 about sqrt(-2 log delta) bandwidths away (3 for the default delta = exp(-4.5)).
      log_nn     -0.5 log(d2_nn + bw^2) with the nearest allowed candidate: diminishing returns in
                 distance (Kozachenko-Leonenko / KoLeo); candidate weights only select candidates."""
    d2 = _pairwise_sq_dist(x)
    if numbers is not None:
        d2 = d2 / numbers
    valid = torch.isfinite(logw).any(dim=1)
    if not valid.any():
        zero = x.sum() * 0
        return zero, {"spread_valid_frac": valid.float().mean(), "spread_nn_d2_per_number": zero.detach()}
    if form == "log_nn":
        nearest_d2 = d2.masked_fill(~torch.isfinite(logw), float("inf"))[..., valid, :].min(dim=-1).values
        density = 0.5 * torch.log(nearest_d2 + bandwidth ** 2)
        density = -density  # loss per row; minimizing pushes the nearest look-alike away
    else:
        scores = (logw - d2 / (2 * bandwidth ** 2))[..., valid, :]
        density = torch.logsumexp(scores, dim=-1) if mode == "soft" else scores.max(dim=-1).values
        if form == "kde_floor":
            density = torch.logaddexp(density, torch.full_like(density, math.log(delta)))
    with torch.no_grad():
        nearest = d2.masked_fill(~torch.isfinite(logw), float("inf"))[..., valid, :].min(dim=-1).values
        per_number = nearest if numbers is not None else nearest / x.shape[-1]
        stats = {"spread_valid_frac": valid.float().mean(), "spread_nn_d2_per_number": per_number.mean()}
    return density.mean(), stats


class SparseStabilization(nn.Module):
    """All new loss terms, built from the train config's `sstab` node (every weight defaults to off).

    Shared settings: `eps` is the resolution of "no change" in scaled units (the code has unit RMS);
    `scale_momentum` sets the running scale used at evaluation. The knobs are the constructor arguments."""

    def __init__(self, prediction_loss="mse", eps=0.1, scale_momentum=0.01, scale_center=False, frameskip=1,
                 lam_change=0.0, lam_use=0.0, change_norm="sum", lam_change_warmup=0, lam_change_delay=0,
                 change_eps_start=None, change_eps_anneal=0, change_penalty="l0", lam_l1=0.0,
                 spread_weight=0.0, spread_tau=0, spread_w_cross=0.25, spread_bw=None, spread_mode="soft",
                 spread_per_token=False, spread_dist="mean", spread_form="kde", spread_delta=math.exp(-4.5),
                 gated_sigreg_weight=0.0, gated_sigreg_kind="swd", gated_sigreg_proj=1024,
                 tc_reg_weight=0.0, tc_reg_kind="swd", tc_reg_proj=1024,
                 kl_rate_weight=0.0, kl_rate=0.1,
                 flip_weight=0.0, flip_low=0.0, flip_high=1.0,
                 lam_inv=0.0,
                 # predictor-head settings, consumed by build_step_predictor
                 change_prob_init=0.5, slab_sd_init=1.0, inv_hidden=512):
        super().__init__()
        if prediction_loss not in ("mse", "spike_slab"):
            raise ValueError("prediction_loss must be mse or spike_slab")
        if change_norm not in ("mean", "sum"):
            raise ValueError("change_norm must be mean (price per number) or sum (price per changed number)")
        if change_penalty not in ("l0", "l1_l0"):
            raise ValueError("change_penalty must be l0 or l1_l0")
        if change_eps_start is not None and change_eps_start <= 0:
            raise ValueError("change_eps_start must be positive")
        if change_eps_anneal < 0 or lam_l1 < 0:
            raise ValueError("change_eps_anneal and lam_l1 must be nonnegative")
        if change_penalty == "l1_l0" and change_eps_anneal <= 0:
            raise ValueError("change_penalty=l1_l0 fades lam_l1 out over change_eps_anneal > 0 updates")
        if lam_change_warmup < 0 or lam_change_delay < 0:
            raise ValueError("lam_change_warmup and lam_change_delay are nonnegative update counts")
        if spread_form not in ("kde", "kde_floor", "log_nn") or not spread_delta > 0:
            raise ValueError("spread_form must be kde, kde_floor or log_nn, and spread_delta positive")
        if spread_dist not in ("mean", "sum"):
            raise ValueError("spread_dist must be mean (per open number) or sum")
        if spread_mode not in ("soft", "hard") or gated_sigreg_kind not in ("swd", "sigreg") \
                or tc_reg_kind not in ("swd", "sigreg"):
            raise ValueError("spread_mode is soft|hard; gated_sigreg_kind and tc_reg_kind are swd|sigreg")
        weights = (lam_change, lam_use, spread_weight, gated_sigreg_weight, tc_reg_weight, kl_rate_weight,
                   flip_weight, lam_inv)
        if eps <= 0 or any(w < 0 for w in weights) or spread_w_cross < 0 or not 0 <= flip_low <= flip_high:
            raise ValueError("sstab: eps > 0, nonnegative weights and w_cross, 0 <= flip_low <= flip_high")
        if not 0 < kl_rate < 1:
            raise ValueError("kl_rate must be in (0, 1)")
        if kl_rate_weight > 0 and prediction_loss != "spike_slab":
            raise ValueError("kl_rate_weight needs the change probabilities of prediction_loss=spike_slab")
        self.prediction_loss = prediction_loss
        self.eps = float(eps)
        self.scale_momentum = scale_momentum
        self.scale_center = scale_center
        self.frameskip = frameskip
        self.lam_change, self.lam_use = lam_change, lam_use
        self.change_norm = change_norm
        self.change_eps_start = None if change_eps_start is None else float(change_eps_start)
        self.change_eps_anneal = int(change_eps_anneal)
        self.change_penalty, self.lam_l1 = change_penalty, lam_l1
        self.lam_change_warmup, self.lam_change_delay = int(lam_change_warmup), int(lam_change_delay)
        # training updates seen so far, for the price schedule; train.py restores it on resume
        self.updates = 0
        self.spread_weight, self.spread_tau, self.spread_w_cross = spread_weight, spread_tau, spread_w_cross
        self.spread_bw = float(spread_bw) if spread_bw is not None else self.eps
        self.spread_mode, self.spread_per_token, self.spread_dist = spread_mode, spread_per_token, spread_dist
        self.spread_form, self.spread_delta = spread_form, float(spread_delta)
        self.gated_sigreg_weight, self.gated_sigreg_kind = gated_sigreg_weight, gated_sigreg_kind
        self.gated_sigreg_proj = gated_sigreg_proj
        self.tc_reg_weight = tc_reg_weight
        self.tc_reg = (RDMReg(target_p=2.0, num_projections=tc_reg_proj, agg="b") if tc_reg_kind == "swd"
                       else SIGReg(num_proj=tc_reg_proj))
        self.sigreg = SIGReg(num_proj=gated_sigreg_proj)  # Epps-Pulley buffers for gated_sigreg_kind=sigreg
        self.kl_rate_weight, self.kl_rate = kl_rate_weight, kl_rate
        self.flip_weight, self.flip_low, self.flip_high = flip_weight, flip_low, flip_high
        self.lam_inv = lam_inv
        self.register_buffer("running_scale", torch.ones(()))
        self.register_buffer("scale_initialized", torch.zeros((), dtype=torch.bool))

    def lam_change_now(self):
        """Change-price weight after `updates` training updates: 0 for lam_change_delay updates, then a
        linear ramp to lam_change over lam_change_warmup updates (a step when the warm-up is 0)."""
        start = self.updates - self.lam_change_delay
        if self.lam_change_warmup <= 0:
            return self.lam_change if start >= 0 else 0.0
        return self.lam_change * min(max(start / self.lam_change_warmup, 0.0), 1.0)

    def _anneal_progress(self):
        """Fraction of the change-price anneal period completed, in [0, 1] (1 when there is none)."""
        if self.change_eps_anneal <= 0:
            return 1.0
        return min(self.updates / self.change_eps_anneal, 1.0)

    def price_eps_now(self):
        """Resolution of the change price only: decays geometrically from change_eps_start to eps over
        change_eps_anneal updates, then stays at eps. The smooth L0 price is flat for changes much
        larger than its eps, so a wide start lets it shrink large existing changes. Metrics, the spike
        and the spread always use eps."""
        if self.change_eps_start is None:
            return self.eps
        return self.change_eps_start * (self.eps / self.change_eps_start) ** self._anneal_progress()

    def lam_l1_now(self):
        """change_penalty=l1_l0: weight of the L1 change term, fading linearly to 0 over the anneal
        period so that the final objective is the L0 price alone."""
        if self.change_penalty != "l1_l0":
            return 0.0
        return self.lam_l1 * (1.0 - self._anneal_progress())

    @property
    def spike_slab(self):
        return self.prediction_loss == "spike_slab"

    def code_scale(self, z):
        """One scalar per batch. Training: RMS of the whole batch, attached; updates the running value.
        Evaluation: the running value (the batch RMS before any training step). scale_center=True uses
        the RMS around the batch mean of each number instead: the plain RMS lets a constant offset shared
        by every frame shrink all scaled differences at once."""
        if self.training or not bool(self.scale_initialized):
            centered = z - z.mean(dim=(0, 1), keepdim=True) if self.scale_center else z
            scale = centered.pow(2).mean().sqrt().clamp_min(1e-6)
            if self.training:
                with torch.no_grad():
                    if bool(self.scale_initialized):
                        self.running_scale.lerp_(scale.detach(), self.scale_momentum)
                    else:
                        self.running_scale.copy_(scale.detach())
                        self.scale_initialized.fill_(True)
            return scale
        return self.running_scale

    # ---- distributional stabilizers -------------------------------------------------------------
    def _gated_swd(self, x, gate):
        """Per-token SWD across the batch (agg="b": one distribution per (frame, token)); target
        Gaussian on open numbers and zero on closed ones (MixSIGReg-style). The target is rescaled by
        the gate's RMS so that its overall RMS matches the unit-RMS code and the term exerts no pressure
        on how many numbers are open."""
        b, t, p, d = x.shape
        target = (torch.randn_like(x) * (gate / gate.pow(2).mean().sqrt().clamp_min(1e-6))).detach()
        proj = torch.randn(self.gated_sigreg_proj, d, device=x.device)
        proj = proj / proj.norm(dim=1, keepdim=True)
        px = torch.sort(x @ proj.T, dim=0).values  # (b, t, p, M)
        pt = torch.sort(target @ proj.T, dim=0).values
        err = (px - pt).pow(2).mean(dim=(0, -1))  # (t, p)
        active = (gate > 0).any(dim=-1)  # tokens with an open number
        return err[:, active].mean() if active.any() else err.sum() * 0

    def _gated_sigreg(self, x, gate):
        """Per-token Epps-Pulley test against N(0, 1) on projections restricted to the open numbers of
        each token; the code is multiplied by the gate RMS so open numbers have unit RMS."""
        b, t, p, d = x.shape
        open_ = (gate > 0).to(x.dtype)  # (p, d)
        x = x * gate.pow(2).mean().sqrt()
        proj = torch.randn(d, self.gated_sigreg_proj, device=x.device)
        proj = proj[None] * open_[:, :, None]  # (p, d, M)
        proj = proj / proj.norm(dim=1, keepdim=True).clamp_min(1e-12)
        values = torch.einsum("btpd,pdm->tpbm", x, proj).unsqueeze(-1) * self.sigreg.t  # (t, p, b, M, knots)
        err = (values.cos().mean(2) - self.sigreg.phi).square() + values.sin().mean(2).square()
        stat = (err @ self.sigreg.weights) * b  # (t, p, M)
        active = open_.sum(-1) > 0
        return stat[:, active].mean() if active.any() else stat.sum() * 0

    def _tc_reg(self, x):
        """TC-SIGReg baseline: Gaussian SWD (agg="b") or SIGReg on codes minus their window mean."""
        r = x - x.mean(dim=1, keepdim=True)
        if isinstance(self.tc_reg, RDMReg):
            return self.tc_reg.reg_loss(r)
        return self.tc_reg(rearrange(r, "b t p d -> t (b p) d"))

    # ---- the objective --------------------------------------------------------------------------
    def objective(self, *, z, gate, gate_module, num_hist, num_pred, detach_target, mu=None,
                  change_logit=None, slab_log_sd=None, act=None, index=None, inverse_head=None):
        """z: (b, T, P, D) gated encoder codes of every frame (unscaled, attached). mu, change_logit,
        slab_log_sd: the spike-and-slab predictor outputs for the num_hist source frames. Returns
        (prediction_loss or None, added_loss, components)."""
        self.to(z.device)
        components = {}
        added = z.new_zeros(())
        scale = self.code_scale(z)
        zs = z / scale
        b, T, P, D = zs.shape
        open_ = (gate > 0).to(zs.dtype) if gate is not None else torch.ones(P, D, device=z.device, dtype=zs.dtype)
        n_open = open_.sum().clamp_min(1)
        eps = self.eps

        # encoder's actual change between every adjacent pair of frames in the window
        dz = zs[:, 1:] - zs[:, :-1]  # (b, T-1, P, D)
        soft_count = (1 - torch.exp(-(dz / eps) ** 2)).sum(dim=(-2, -1))  # (b, T-1), in numbers
        price_eps = self.price_eps_now()
        price_count = soft_count if price_eps == eps else (1 - torch.exp(-(dz / price_eps) ** 2)).sum(dim=(-2, -1))
        # sum: price per changed number; mean: the changed fraction, so the weight is width-independent
        norm = P * D if self.change_norm == "mean" else 1
        change_price = (price_count / norm).mean()
        lam_change, lam_l1 = self.lam_change_now(), self.lam_l1_now()
        if self.training:
            self.updates += 1
        if lam_change > 0:
            added = added + lam_change * change_price
        components["change_price"] = change_price
        components["lam_change_effective"] = z.new_tensor(float(lam_change))
        if self.change_penalty == "l1_l0":
            change_l1 = (dz.abs().sum(dim=(-2, -1)) / norm).mean()  # gradient on every change, any size
            if lam_l1 > 0:
                added = added + lam_l1 * change_l1
            components["change_l1"] = change_l1
            components["lam_l1_effective"] = z.new_tensor(float(lam_l1))
        if self.change_eps_start is not None:
            components["change_price_eps"] = z.new_tensor(float(price_eps))
        with torch.no_grad():
            components["sstab_scale"] = scale.detach()
            for factor, name in ((0.5, "0p5"), (1.0, "1"), (2.0, "2")):
                moved = dz.abs() > factor * eps
                components[f"change_rate_eps{name}"] = moved.float().mean()
                components[f"change_rate_open_eps{name}"] = (moved * open_).sum() / (n_open * b * (T - 1))
            components["token_change_rate"] = ((dz.abs() > eps) & (open_ > 0)).any(-1).float().mean()
            flat = zs.reshape(b * T, P * D)
            components["code_var_frac"] = flat.var(dim=0, unbiased=False).mean() / flat.pow(2).mean().clamp_min(1e-12)

        if gate_module is not None:
            expected = gate_module.open_probability().sum()
            if self.lam_use > 0:
                added = added + self.lam_use * expected
            components["use_expected_numbers"] = expected
            with torch.no_grad():
                deterministic = gate_module.open_mask()
                components["use_open_frac"] = deterministic.float().mean()
                components["use_open_numbers"] = deterministic.float().sum()
                components["use_open_tokens"] = deterministic.any(-1).float().sum()
                components["use_sample_open_frac"] = open_.mean()

        prediction = None
        if self.spike_slab:
            src = zs[:, :num_hist]
            tgt = zs[:, num_pred:]
            if detach_target:
                tgt = tgt.detach()
            d = tgt - src
            mus = mu / scale
            log_sd = slab_log_sd.view(1, 1, P, 1)
            # closed numbers are deterministic zeros: they enter neither density
            spike = -0.5 * ((d / eps) ** 2 * open_).sum(-1) - open_.sum(-1) * (math.log(eps) + 0.5 * LOG_2PI)
            slab = (-0.5 * (((d - mus) / log_sd.exp()) ** 2 * open_).sum(-1)
                    - (open_ * (log_sd + 0.5 * LOG_2PI)).sum(-1))
            log_lik = torch.logaddexp(F.logsigmoid(-change_logit) + spike, F.logsigmoid(change_logit) + slab)
            prediction = -log_lik.sum(-1).mean() / n_open  # per open number, mean over examples and steps
            components["pred_nll"] = prediction
            with torch.no_grad():
                prob = change_logit.sigmoid()
                changed = ((d.abs() > eps) & (open_ > 0)).any(-1)
                components["p_mean"] = prob.mean()
                components["p_ge_half_frac"] = (change_logit >= 0).float().mean()
                components["pred_token_change_rate"] = changed.float().mean()
                components["p_agreement"] = ((change_logit >= 0) == changed).float().mean()
                components["slab_sd_mean"] = slab_log_sd.exp().mean()
            if self.kl_rate_weight > 0:
                r = self.kl_rate
                prob = change_logit.sigmoid()
                kl = (prob * (F.logsigmoid(change_logit) - math.log(r))
                      + (1 - prob) * (F.logsigmoid(-change_logit) - math.log(1 - r))).mean()
                added = added + self.kl_rate_weight * kl
                components["kl_rate_loss"] = kl

        if self.flip_weight > 0:
            fraction = soft_count / (P * D)
            hinge = (F.relu(self.flip_low - fraction) ** 2 + F.relu(fraction - self.flip_high) ** 2).mean()
            added = added + self.flip_weight * hinge
            components["flip_window_loss"] = hinge

        if self.spread_weight > 0:
            if index is None:
                raise ValueError("NNSpread needs episode ids and start frames: set training.return_index=true")
            index = index.to(z.device)
            episode = index[:, 0].repeat_interleave(T)
            time = (index[:, 1:2] + torch.arange(T, device=z.device) * self.frameskip).reshape(-1)
            logw = spread_log_weights(episode, time, self.spread_tau, self.spread_w_cross)
            x = zs.reshape(b * T, P, D)
            x = x.transpose(0, 1) if self.spread_per_token else x.reshape(b * T, P * D)
            numbers = None
            if self.spread_dist == "mean":
                # closed numbers are zero in every frame and add nothing to the sum; average over open ones
                numbers = open_.sum(-1).clamp_min(1).view(P, 1, 1) if self.spread_per_token else n_open
            spread, stats = nn_spread(x, logw, self.spread_bw, self.spread_mode, numbers=numbers,
                                      form=self.spread_form, delta=self.spread_delta)
            added = added + self.spread_weight * spread
            components["spread_loss"] = spread
            components.update(stats)

        if self.gated_sigreg_weight > 0:
            gate_values = gate if gate is not None else open_
            gated = (self._gated_swd(zs, gate_values) if self.gated_sigreg_kind == "swd"
                     else self._gated_sigreg(zs, gate_values))
            added = added + self.gated_sigreg_weight * gated
            components["gated_sigreg_loss"] = gated

        if self.tc_reg_weight > 0:
            tc = self._tc_reg(zs)
            added = added + self.tc_reg_weight * tc
            components["tc_reg_loss"] = tc

        if self.lam_inv > 0:
            pair = torch.cat([zs[:, :-1].flatten(2), zs[:, 1:].flatten(2)], dim=-1)  # (b, T-1, 2 P D)
            predicted = inverse_head(pair)
            inverse = F.mse_loss(predicted, act[:, :-1].to(predicted.dtype))
            added = added + self.lam_inv * inverse
            components["inv_loss"] = inverse

        return prediction, added, components
