"""Signed residual updates with static or context-dependent coordinate gates."""

import inspect
import math

import torch
from torch import nn


class CoordinateGate(nn.Module):
    """Gate coordinates, keeping amplitude prediction in a separate module.

    Hard-concrete training samples have exact zeros and ones. Their expected
    nonzero fraction has an analytic, differentiable expression. Evaluation uses
    a deterministic stretched sigmoid, whose support can differ from that
    training expectation. A sigmoid gate only attenuates and is not exact sparsity.
    Top-k gates select exactly k coordinates. Their sigmoid straight-through
    derivative is only a training surrogate. Random controls keep saved support
    or a frozen context-dependent score function, including during planning.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        mode="dynamic",
        gate_type="hard_concrete",
        hidden_dim=128,
        init_active=0.5,
        temperature=2.0 / 3.0,
        lower=-0.1,
        upper=1.1,
        k=None,
        support_seed=0,
    ):
        super().__init__()
        if mode not in ("static", "dynamic"):
            raise ValueError("mask mode must be static or dynamic")
        if gate_type not in ("sigmoid", "hard_concrete", "topk", "random_topk"):
            raise ValueError("unsupported gate_type")
        if not 0 < init_active < 1:
            raise ValueError("init_active must be strictly between zero and one")
        if not math.isfinite(temperature) or temperature <= 0 or not lower < 0 < 1 < upper:
            raise ValueError("hard-concrete requires temperature > 0 and lower < 0 < 1 < upper")
        if min(state_dim, action_dim, hidden_dim) <= 0:
            raise ValueError("gate dimensions must be positive")
        if gate_type in ("topk", "random_topk"):
            if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= state_dim:
                raise ValueError("exact-budget masks require integer k in [1, state_dim]")
        elif k is not None:
            raise ValueError("k is only valid for exact-budget masks")
        if isinstance(support_seed, bool) or not isinstance(support_seed, int) or support_seed < 0:
            raise ValueError("support_seed must be a nonnegative integer")
        self.mode = mode
        self.gate_type = gate_type
        self.temperature = temperature
        self.lower = lower
        self.upper = upper
        self.init_active = init_active
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.k = k
        self.support_seed = support_seed
        if gate_type == "random_topk" and mode == "static":
            self.register_buffer("fixed_support", torch.zeros(state_dim))
        elif mode == "static":
            # Keep logits vector-shaped so optimizer rules treat them like biases.
            self.log_alpha = nn.Parameter(torch.empty(state_dim))
        else:
            self.net = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, state_dim),
            )
        self.reset_output_()
        if gate_type == "random_topk":
            self.requires_grad_(False)

    def reset_output_(self):
        """Restore the requested initial gate cost, including after muP init."""
        if self.gate_type in ("topk", "random_topk"):
            generator = torch.Generator(device="cpu").manual_seed(self.support_seed)
            with torch.no_grad():
                if self.gate_type == "random_topk" and self.mode == "static":
                    support = torch.zeros(self.state_dim)
                    support[torch.randperm(self.state_dim, generator=generator)[:self.k]] = 1
                    self.fixed_support.copy_(support)
                elif self.gate_type == "random_topk":
                    # Rebuild the entire frozen score function from its own RNG.
                    # This is also safe if a caller reapplies muP to a gate alone.
                    for layer in (self.net[0], self.net[-1]):
                        weights = torch.randn(layer.weight.shape, generator=generator) / math.sqrt(layer.in_features)
                        layer.weight.copy_(weights)
                        layer.bias.zero_()
                else:
                    bias = .01 * torch.randn(self.state_dim, generator=generator)
                    if self.mode == "static":
                        self.log_alpha.copy_(bias)
                    else:
                        nn.init.zeros_(self.net[-1].weight)
                        self.net[-1].bias.copy_(bias)
            return
        initial_logit = math.log(self.init_active / (1.0 - self.init_active))
        if self.gate_type == "hard_concrete":
            initial_logit += self.temperature * math.log(-self.lower / self.upper)
        with torch.no_grad():
            if self.mode == "static":
                self.log_alpha.fill_(initial_logit)
            else:
                nn.init.zeros_(self.net[-1].weight)
                nn.init.constant_(self.net[-1].bias, initial_logit)

    def forward(self, state, action):
        if self.gate_type == "random_topk" and self.mode == "static":
            gate = self.fixed_support.expand_as(state)
            return gate, gate
        if self.mode == "static":
            logits = self.log_alpha
        else:
            if self.gate_type == "random_topk":
                # The model may optimize signed amplitudes, but cannot optimize
                # its encoder by differentiating through random support scores.
                state, action = state.detach(), action.detach()
            action_tokens = action.unsqueeze(2).expand(*state.shape[:-1], action.shape[-1])
            logits = self.net(torch.cat((state, action_tokens), dim=-1))

        if self.gate_type in ("topk", "random_topk"):
            # Stable ordering supplies deterministic coordinate tie handling and
            # does not depend on the order of planner candidates in a batch.
            indices = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :self.k]
            hard = torch.zeros_like(logits).scatter_(-1, indices, 1)
            if self.gate_type == "topk" and self.training:
                soft = (logits / self.temperature).sigmoid()
                gate = hard + (soft - soft.detach())
            else:
                gate = hard
            cost = hard
        elif self.gate_type == "sigmoid":
            gate = logits.sigmoid()
            cost = gate
        else:
            cost = (logits - self.temperature * math.log(-self.lower / self.upper)).sigmoid()
            if self.training:
                eps = torch.finfo(logits.dtype).eps
                uniform = torch.rand_like(logits).clamp(eps, 1 - eps)
                concrete = ((uniform.log() - (-uniform).log1p() + logits) / self.temperature).sigmoid()
            else:
                concrete = logits.sigmoid()
            gate = (concrete * (self.upper - self.lower) + self.lower).clamp(0, 1)

        # A static gate is sampled once per forward and shared across examples,
        # timesteps and patches. Only the dynamic gate can change within a window.
        return gate.expand_as(state), cost.expand_as(state)


class MaskedUpdatePredictor(nn.Module):
    """Wrap an existing causal predictor without changing its tensor interface.

    The dynamic gate sees the current latent token and embedded action at the
    same timestep. It never sees the next observation. The magnitude predictor
    retains its existing history and action conditioning. Both modules are saved
    and optimized as part of the existing predictor checkpoint slot.
    """

    supports_update_aux = True

    def __init__(self, predictor, state_dim, action_dim, **gate_kwargs):
        super().__init__()
        self.predictor = predictor
        # Gates are constructed on CPU before accelerator.prepare. Their random
        # initialization must not shift later shared encoder/predictor muP draws.
        with torch.random.fork_rng(devices=[]):
            self.gate = CoordinateGate(state_dim, action_dim, **gate_kwargs)

    def forward(self, state, action, return_aux=False):
        raw_update = self.predictor(state, action)
        gate, gate_cost = self.gate(state, action)
        update = raw_update * gate
        if return_aux:
            return update, {
                "raw_update": raw_update,
                "gate": gate,
                "gate_cost": gate_cost.mean(),
                "gate_expected_activity": gate_cost,
                "gate_expected_activity_per_token": gate_cost.mean(dim=-1),
                "hard_concrete": self.gate.gate_type == "hard_concrete",
            }
        return update


def validate_update_mask_config(predictor, mask_cfg, state_dim, action_dim):
    """Reject resuming a pickled gate under a different declared configuration."""
    predictor = getattr(predictor, "module", predictor)
    expects_mask = mask_cfg is not None and mask_cfg.get("_target_", None) is not None
    has_mask = isinstance(predictor, MaskedUpdatePredictor)
    mismatch = "saved predictor mask does not match update_mask config; use a fresh run directory"
    if expects_mask != has_mask:
        raise ValueError(mismatch)
    if not has_mask:
        return
    dimensions = {"state_dim": state_dim, "action_dim": action_dim}
    for name, parameter in inspect.signature(CoordinateGate.__init__).parameters.items():
        if name == "self":
            continue
        expected = dimensions[name] if name in dimensions else mask_cfg.get(name, parameter.default)
        # Historical pickles predate exact-support settings. Missing attributes
        # keep their constructor defaults, while declared changes still fail.
        actual = getattr(predictor.gate, name, parameter.default)
        if actual != expected:
            raise ValueError(f"{mismatch} ({name}: checkpoint={actual!r}, config={expected!r})")
