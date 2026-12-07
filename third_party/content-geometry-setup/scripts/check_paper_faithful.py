"""Checks for the reproduction arm (models/paper_faithful.py, conf/train_paper_faithful.yaml) and the
planner options of the paper protocol (action bound, staged cost).

Run inside the training environment (CPU): python scripts/check_paper_faithful.py
"""
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from models.infojepa_modules import Link, SVReg  # noqa: E402
from models.paper_faithful import ConcatARPredictor, SmallResNetGeM  # noqa: E402
from models.visual_world_model import VWorldModel  # noqa: E402

D, A = 16, 4


def predictor(gate=None):
    torch.manual_seed(1)
    return ConcatARPredictor(num_frames=3, input_dim=D, action_dim=A, depth=2, heads=4, output_gate_init=gate).eval()


def model(residual, gate=None, **kw):
    torch.manual_seed(0)
    enc = SmallResNetGeM(emb_dim=D, widths=(8, 8, 16, 16, 32))
    return VWorldModel(image_size=64, num_hist=3, num_pred=1, encoder=enc, predictor=predictor(gate),
                       proprio_encoder=nn.Identity(), action_encoder=nn.Linear(10, A), decoder=None,
                       action_conditioning="adaln", link=Link(kind="identity"), train_encoder=True,
                       train_predictor=True, train_decoder=False, residual=residual, detach_target=False,
                       regularizer=None, reg_weight=0.0, z_regularizer=SVReg(num_proj=64), z_reg_weight=100.0, **kw)


class Modules(unittest.TestCase):
    def test_encoder_contract_and_output_norm(self):
        enc = SmallResNetGeM(emb_dim=D, widths=(8, 8, 16, 16, 32))
        z = enc(torch.randn(5, 3, 64, 64))
        self.assertEqual(z.shape, (5, 1, D))
        torch.testing.assert_close(z[:, 0].mean(-1), torch.zeros(5), atol=1e-5, rtol=0)
        torch.testing.assert_close(z[:, 0].var(-1, unbiased=False), torch.ones(5), atol=1e-3, rtol=0)
        self.assertEqual((enc.latent_ndim, enc.num_patches, enc.emb_dim), (1, 1, D))

    def test_predictor_is_causal_and_gated(self):
        p = predictor()
        x, c = torch.randn(2, 3, 1, D), torch.randn(2, 3, A)
        out = p(x, c)
        self.assertEqual(out.shape, (2, 3, 1, D))
        x2, c2 = x.clone(), c.clone()
        x2[:, 2], c2[:, 2] = torch.randn(2, 1, D), torch.randn(2, A)
        out2 = p(x2, c2)
        torch.testing.assert_close(out[:, :2], out2[:, :2], atol=1e-6, rtol=0)     # past outputs ignore the future
        self.assertGreater((out[:, 2] - out2[:, 2]).abs().max().item(), 1e-3)
        c3 = c.clone()
        c3[:, 0] += 1.0
        self.assertGreater((p(x, c3)[:, 0] - out[:, 0]).abs().max().item(), 1e-4)  # the action is used
        torch.testing.assert_close(predictor(0.1)(x, c), 0.1 * out, atol=1e-6, rtol=0)

    def test_world_model_rows(self):
        obs, act = {"visual": torch.randn(4, 4, 3, 64, 64)}, torch.randn(4, 4, 10)
        for residual, gate, kw in ((False, None, {}), (True, 0.1, {"slow_weight": 0.01}), (True, 0.1, {"slow_weight": 1.0})):
            m = model(residual, gate, **kw)
            _, _, _, loss, parts = m(obs, act)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(q.grad is not None and q.grad.abs().sum() > 0 for q in m.encoder.parameters()))
            self.assertEqual("slow_loss" in parts, bool(kw))
            roll, _ = m.rollout({"visual": obs["visual"][:, :3]}, act)
            self.assertEqual(roll["visual"].shape, (4, 5, 1, D))


class Planner(unittest.TestCase):
    def _planner(self, **kw):
        from planning.cem import CEMPlanner

        class Wm(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def encode_obs_linked(self, obs):
                return {"visual": obs["visual"]}

            def rollout(self, obs_0, act):
                # state = cumulative sum of the first action coordinate; goal reached by large actions
                z = obs_0["visual"][:, -1:] + act[..., :1].cumsum(1).unsqueeze(-1)
                return {"visual": torch.cat([obs_0["visual"], z], 1)}, None

        class Pre:
            def transform_obs(self, obs):
                return obs

        class Run:
            def log(self, *a, **k):
                pass

        planner = CEMPlanner(horizon=3, topk=5, num_samples=40, var_scale=1, opt_steps=6, eval_every=1, wm=Wm(),
                             action_dim=2, objective_fn=__import__("planning.objectives", fromlist=["x"]).create_objective_fn(0, 2, "last"),
                             preprocessor=Pre(), evaluator=None, wandb_run=Run(), **kw)
        return planner

    def test_action_bound_and_staged_cost(self):
        obs_0 = {"visual": torch.zeros(1, 1, 1, 1)}
        obs_g = {"visual": torch.full((1, 1, 1, 1), 50.0)}          # far goal: unbounded CEM grows its actions
        torch.manual_seed(0)
        free, _ = self._planner().plan(obs_0, obs_g)
        torch.manual_seed(0)
        bound, _ = self._planner(action_bound=1.5).plan(obs_0, obs_g)
        self.assertGreater(free.abs().max().item(), 1.5)
        self.assertLessEqual(bound.abs().max().item(), 1.5 + 1e-6)
        torch.manual_seed(0)
        staged, _ = self._planner(action_bound=1.5, staged_cost=True).plan(obs_0, obs_g)
        self.assertEqual(staged.shape, (1, 3, 2))


class Config(unittest.TestCase):
    def test_rows_compose_and_build(self):
        import hydra
        from hydra import compose, initialize_config_dir
        os.environ.setdefault("DATASET_DIR", str(REPO / "data"))  # only needed so that interpolations resolve; no data is read
        rows = {"floor": ["residual=false"],
                "full_0.01": ["residual=true", "+predictor.output_gate_init=0.1", "+slow_weight=0.01"],
                "full_1": ["residual=true", "+predictor.output_gate_init=0.1", "+slow_weight=1"]}
        with initialize_config_dir(config_dir=str(REPO / "conf"), version_base=None):
            for name, overrides in rows.items():
                cfg = compose(config_name="train_paper_faithful", overrides=overrides)
                self.assertEqual((cfg.embed_dim, cfg.action_emb_dim, cfg.training.batch_size, cfg.mup), (128, 10, 32, False))
                self.assertEqual(cfg.z_regularizer._target_, "models.infojepa_modules.SVReg")
                self.assertEqual(cfg.training.max_train_batches, 50000)
                enc = hydra.utils.instantiate(cfg.encoder)
                self.assertEqual(enc(torch.randn(1, 3, 224, 224)).shape, (1, 1, 128))


if __name__ == "__main__":
    unittest.main(verbosity=1)
