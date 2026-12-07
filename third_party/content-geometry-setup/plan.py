import os
import gym
import json
import hashlib
import hydra
import random
import torch
import pickle
import wandb
import logging
import warnings
import numpy as np
import submitit
from itertools import product
from pathlib import Path
from einops import rearrange
from omegaconf import OmegaConf, open_dict

from env.venv import SubprocVectorEnv
from custom_resolvers import replace_slash
from preprocessor import Preprocessor
from planning.evaluator import PlanEvaluator
from utils import cfg_to_dict, seed

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

ALL_MODEL_KEYS = [
    "encoder",
    "predictor",
    "decoder",
    "proprio_encoder",
    "action_encoder",
    "link",  # RDMReg link h(.); part of the forward path
]


def _state_fingerprint(state):
    """Hash numeric state values consistently across NumPy/Torch dtypes."""
    if torch.is_tensor(state):
        state = state.detach().cpu().numpy()
    values = np.array(state, dtype="<f8", order="C", copy=True)
    values[values == 0] = 0  # normalize signed zero without changing the source
    digest = hashlib.sha256(json.dumps(list(values.shape)).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _json_value(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def planning_main_in_dir(working_dir, cfg_dict):
    os.chdir(working_dir)
    return planning_main(cfg_dict=cfg_dict)

def launch_plan_jobs(
    epoch,
    cfg_dicts,
    plan_output_dir,
):
    with submitit.helpers.clean_env():
        jobs = []
        for cfg_dict in cfg_dicts:
            subdir_name = f"{cfg_dict['planner']['name']}_goal_source={cfg_dict['goal_source']}_goal_H={cfg_dict['goal_H']}_alpha={cfg_dict['objective']['alpha']}"
            subdir_path = os.path.join(plan_output_dir, subdir_name)
            executor = submitit.AutoExecutor(
                folder=subdir_path, slurm_max_num_timeout=20
            )
            executor.update_parameters(
                **{
                    k: v
                    for k, v in cfg_dict["hydra"]["launcher"].items()
                    if k != "submitit_folder"
                }
            )
            cfg_dict["saved_folder"] = subdir_path
            cfg_dict["wandb_logging"] = False  # don't init wandb
            job = executor.submit(planning_main_in_dir, subdir_path, cfg_dict)
            jobs.append((epoch, subdir_name, job))
            print(
                f"Submitted evaluation job for checkpoint: {subdir_path}, job id: {job.job_id}"
            )
        return jobs


def build_plan_cfg_dicts(
    plan_cfg_path="",
    ckpt_base_path="",
    model_name="",
    model_epoch="final",
    planner=["gd", "cem"],
    goal_source=["dset"],
    goal_H=[1, 5, 10],
    alpha=[0, 0.1, 1],
):
    """
    Return a list of plan overrides, for model_path, add a key in the dict {"model_path": model_path}.
    """
    config_path = os.path.dirname(plan_cfg_path)
    overrides = [
        {
            "planner": p,
            "goal_source": g_source,
            "goal_H": g_H,
            "ckpt_base_path": ckpt_base_path,
            "model_name": model_name,
            "model_epoch": model_epoch,
            "objective": {"alpha": a},
        }
        for p, g_source, g_H, a in product(planner, goal_source, goal_H, alpha)
    ]
    cfg = OmegaConf.load(plan_cfg_path)
    cfg_dicts = []
    for override_args in overrides:
        planner = override_args["planner"]
        planner_cfg = OmegaConf.load(
            os.path.join(config_path, f"planner/{planner}.yaml")
        )
        cfg["planner"] = OmegaConf.merge(cfg.get("planner", {}), planner_cfg)
        override_args.pop("planner")
        cfg = OmegaConf.merge(cfg, OmegaConf.create(override_args))
        cfg_dict = OmegaConf.to_container(cfg)
        cfg_dict["planner"]["horizon"] = cfg_dict["goal_H"]  # assume planning horizon equals to goal horizon
        cfg_dicts.append(cfg_dict)
    return cfg_dicts


class PlanWorkspace:
    def __init__(
        self,
        cfg_dict: dict,
        wm: torch.nn.Module,
        dset,
        env: SubprocVectorEnv,
        env_name: str,
        frameskip: int,
        wandb_run: wandb.run,
    ):
        self.cfg_dict = cfg_dict
        self.wm = wm
        self.dset = dset
        self.env = env
        self.env_name = env_name
        self.frameskip = frameskip
        self.wandb_run = wandb_run
        self.device = next(wm.parameters()).device

        # have different seeds for each planning instances
        self.eval_seed = [cfg_dict["seed"] * n + 1 for n in range(cfg_dict["n_evals"])]
        print("eval_seed: ", self.eval_seed)
        self.n_evals = cfg_dict["n_evals"]
        self.goal_source = cfg_dict["goal_source"]
        self.goal_panel = None
        if cfg_dict.get("goal_exclusion_files") is not None and self.goal_source != "dset":
            raise ValueError("goal_exclusion_files requires goal_source=dset")
        self.goal_H = cfg_dict["goal_H"]
        self.action_dim = self.dset.action_dim * self.frameskip
        self.debug_dset_init = cfg_dict["debug_dset_init"]

        objective_fn = hydra.utils.call(
            cfg_dict["objective"],
        )
        self.objective_fn = objective_fn

        self.data_preprocessor = Preprocessor(
            action_mean=self.dset.action_mean,
            action_std=self.dset.action_std,
            state_mean=self.dset.state_mean,
            state_std=self.dset.state_std,
            proprio_mean=self.dset.proprio_mean,
            proprio_std=self.dset.proprio_std,
            transform=self.dset.transform,
        )

        if self.cfg_dict["goal_source"] == "file":
            self.prepare_targets_from_file(cfg_dict["goal_file_path"])
        else:
            self.prepare_targets()

        self.evaluator = PlanEvaluator(
            obs_0=self.obs_0,
            obs_g=self.obs_g,
            state_0=self.state_0,
            state_g=self.state_g,
            env=self.env,
            wm=self.wm,
            frameskip=self.frameskip,
            seed=self.eval_seed,
            preprocessor=self.data_preprocessor,
            n_plot_samples=self.cfg_dict["n_plot_samples"],
        )

        if self.wandb_run is None or isinstance(
            self.wandb_run, wandb.sdk.lib.disabled.RunDisabled
        ):
            self.wandb_run = DummyWandbRun()

        self.log_filename = "logs.json"  # planner and final eval logs are dumped here
        self.planner = hydra.utils.instantiate(
            self.cfg_dict["planner"],
            wm=self.wm,
            env=self.env,  # only for mpc
            action_dim=self.action_dim,
            objective_fn=objective_fn,
            preprocessor=self.data_preprocessor,
            evaluator=self.evaluator,
            wandb_run=self.wandb_run,
            log_filename=self.log_filename,
        )

        from planning.mpc import MPCPlanner
        if isinstance(self.planner, MPCPlanner):
            self.planner.sub_planner.horizon = cfg_dict["goal_H"]
            # By default a whole plan is executed before replanning. `replan_every` (model steps) overrides
            # that; without it a `planner.n_taken_actions` override has no effect.
            self.planner.n_taken_actions = cfg_dict.get("replan_every", None) or cfg_dict["goal_H"]
        else:
            self.planner.horizon = cfg_dict["goal_H"]

        self.dump_targets()

    def prepare_targets(self):
        states = []
        actions = []
        observations = []
        
        if self.goal_source == "random_state":
            # update env config from val trajs
            observations, states, actions, env_info = (
                self.sample_traj_segment_from_dset(traj_len=2)
            )
            self.env.update_env(env_info)

            # sample random states
            rand_init_state, rand_goal_state = self.env.sample_random_init_goal_states(
                self.eval_seed
            )
            if self.env_name == "deformable_env": # take rand init state from dset for deformable envs
                rand_init_state = np.array([x[0] for x in states])

            obs_0, state_0 = self.env.prepare(self.eval_seed, rand_init_state)
            obs_g, state_g = self.env.prepare(self.eval_seed, rand_goal_state)

            # add dim for t
            for k in obs_0.keys():
                obs_0[k] = np.expand_dims(obs_0[k], axis=1)
                obs_g[k] = np.expand_dims(obs_g[k], axis=1)

            self.obs_0 = obs_0
            self.obs_g = obs_g
            self.state_0 = rand_init_state  # (b, d)
            self.state_g = rand_goal_state
            self.gt_actions = None
        else:
            # update env config from val trajs
            observations, states, actions, env_info = (
                self.sample_traj_segment_from_dset(traj_len=self.frameskip * self.goal_H + 1)
            )
            self.env.update_env(env_info)

            # get states from val trajs
            init_state = [x[0] for x in states]
            init_state = np.array(init_state)
            actions = torch.stack(actions)
            if self.goal_source == "random_action":
                actions = torch.randn_like(actions)
            wm_actions = rearrange(actions, "b (t f) d -> b t (f d)", f=self.frameskip)
            exec_actions = self.data_preprocessor.denormalize_actions(actions)
            # replay actions in env to get gt obses
            rollout_obses, rollout_states = self.env.rollout(
                self.eval_seed, init_state, exec_actions.numpy()
            )
            self.obs_0 = {
                key: np.expand_dims(arr[:, 0], axis=1)
                for key, arr in rollout_obses.items()
            }
            self.obs_g = {
                key: np.expand_dims(arr[:, -1], axis=1)
                for key, arr in rollout_obses.items()
            }
            self.state_0 = init_state  # (b, d)
            self.state_g = rollout_states[:, -1]  # (b, d)
            self.gt_actions = wm_actions

    def sample_traj_segment_from_dset(self, traj_len):
        exclusion_files = self.cfg_dict.get("goal_exclusion_files")
        if exclusion_files is not None:
            return self._sample_heldout_traj_segments(traj_len, exclusion_files)
        states = []
        actions = []
        observations = []
        env_info = []
        selected = []

        # Check if any trajectory is long enough
        valid_traj = [
            self.dset[i][0]["visual"].shape[0]
            for i in range(len(self.dset))
            if self.dset[i][0]["visual"].shape[0] >= traj_len
        ]
        if len(valid_traj) == 0:
            raise ValueError("No trajectory in the dataset is long enough.")

        # sample init_states from dset
        for i in range(self.n_evals):
            max_offset = -1
            while max_offset < 0:  # filter out traj that are not long enough
                traj_id = random.randint(0, len(self.dset) - 1)
                obs, act, state, e_info = self.dset[traj_id]
                max_offset = obs["visual"].shape[0] - traj_len
            state = state.numpy()
            offset = random.randint(0, max_offset)
            selected.append({"trajectory_index": traj_id, "offset": offset})
            obs = {
                key: arr[offset : offset + traj_len]
                for key, arr in obs.items()
            }
            state = state[offset : offset + traj_len]
            act = act[offset : offset + self.frameskip * self.goal_H]
            actions.append(act)
            states.append(state)
            observations.append(obs)
            env_info.append(e_info)
        self.goal_panel = {"sampling": "legacy_with_replacement", "exclusion_files": [], "selected": selected}
        return observations, states, actions, env_info

    def _sample_heldout_traj_segments(self, traj_len, exclusion_files):
        if self.goal_source != "dset":
            raise ValueError("goal_exclusion_files requires goal_source=dset")
        if not isinstance(exclusion_files, (list, tuple)):
            raise ValueError("goal_exclusion_files must be a list of plan_targets.pkl paths")
        excluded = set()
        sources = []
        for filename in exclusion_files:
            path = Path(filename).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Goal exclusion file does not exist: {path}")
            payload = path.read_bytes()
            targets = pickle.loads(payload)
            if not isinstance(targets, dict) or "state_0" not in targets:
                raise ValueError(f"Goal exclusion file has no state_0 panel: {path}")
            starts = np.asarray(targets["state_0"])
            if starts.ndim < 2:
                raise ValueError(f"Goal exclusion state_0 must have an episode dimension: {path}")
            excluded.update(_state_fingerprint(state) for state in starts)
            sources.append({"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(), "n_starts": len(starts)})

        # Enumerating the finite validation split avoids unbounded rejection when
        # an exclusion panel covers all available starts or many states repeat.
        candidates = {}
        for traj_id in range(len(self.dset)):
            obs, _, state, _ = self.dset[traj_id]
            max_offset = obs["visual"].shape[0] - traj_len
            for offset in range(max_offset + 1):
                fingerprint = _state_fingerprint(state[offset])
                if fingerprint not in excluded:
                    candidates.setdefault(fingerprint, (traj_id, offset, fingerprint))
        if len(candidates) < self.n_evals:
            raise ValueError(
                f"Requested {self.n_evals} unique held-out starts but only {len(candidates)} are admissible "
                f"after excluding {len(excluded)} starts."
            )
        choices = random.sample(list(candidates.values()), self.n_evals)
        observations, states, actions, env_info, selected = [], [], [], [], []
        for traj_id, offset, fingerprint in choices:
            obs, act, state, e_info = self.dset[traj_id]
            state = state.numpy() if torch.is_tensor(state) else np.asarray(state)
            observations.append({key: value[offset:offset + traj_len] for key, value in obs.items()})
            states.append(state[offset:offset + traj_len])
            actions.append(act[offset:offset + self.frameskip * self.goal_H])
            env_info.append(e_info)
            selected.append({"trajectory_index": traj_id, "offset": offset, "start_fingerprint": fingerprint})
        self.goal_panel = {
            "sampling": "unique_starts_excluding_panels", "exclusion_files": sources,
            "excluded_unique_starts": len(excluded), "admissible_unique_starts": len(candidates),
            "selected": selected,
        }
        return observations, states, actions, env_info

    def prepare_targets_from_file(self, file_path):
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        self.obs_0 = data["obs_0"]
        self.obs_g = data["obs_g"]
        self.state_0 = data["state_0"]
        self.state_g = data["state_g"]
        self.gt_actions = data["gt_actions"]
        self.goal_H = data["goal_H"]
        self.goal_panel = data.get("goal_panel")

    def _goal_panel_metadata(self):
        panel = dict(self.goal_panel or {})
        previous = panel.get("selected", [])
        selected = []
        for index, (start, goal) in enumerate(zip(self.state_0, self.state_g)):
            entry = dict(previous[index]) if index < len(previous) else {}
            entry.update({
                "episode_index": index, "eval_seed": int(self.eval_seed[index]),
                "start_fingerprint": _state_fingerprint(start), "goal_fingerprint": _state_fingerprint(goal),
            })
            selected.append(entry)
        identity = {"frameskip": self.frameskip, "goal_H": self.goal_H,
                    "targets": [[entry["start_fingerprint"], entry["goal_fingerprint"]] for entry in selected]}
        panel.update({
            "schema_version": 1, "goal_source": self.goal_source, "planning_seed": self.cfg_dict["seed"],
            "frameskip": self.frameskip, "goal_H": self.goal_H, "n_evals": len(selected),
            "fingerprint_format": "sha256(shape + little-endian-float64-values)",
            "panel_id": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            "selected": selected,
        })
        return panel

    def dump_targets(self):
        self.goal_panel = self._goal_panel_metadata()
        Path("goal_panel.json").write_text(json.dumps(_json_value(self.goal_panel), indent=2, allow_nan=False) + "\n")
        with open("plan_targets.pkl", "wb") as f:
            pickle.dump(
                {
                    "obs_0": self.obs_0,
                    "obs_g": self.obs_g,
                    "state_0": self.state_0,
                    "state_g": self.state_g,
                    "gt_actions": self.gt_actions,
                    "goal_H": self.goal_H,
                    "goal_panel": self.goal_panel,
                },
                f,
            )
        file_path = os.path.abspath("plan_targets.pkl")
        print(f"Dumped plan targets to {file_path}")

    def ranking_test(self):
        """Fixed-candidate ranking test: for the same candidate action sequences
        per start, compare the model's predicted cost to the goal with the true outcome in the simulator.
        Families: own = the data sequence that leads from this start to its goal; data = sequences of other
        starts; perturbed = own plus Gaussian noise (0.25, 0.5, 1.0); gaussian = N(0, 1), the planner's initial
        distribution; wide = N(0, 4) clamped to +/-4. Candidates depend only on `ranking_seed`."""
        from utils import move_to_device
        if self.gt_actions is None:
            raise ValueError("ranking_test needs data action sequences (goal_source=file or dset)")
        rng = torch.Generator().manual_seed(int(self.cfg_dict.get("ranking_seed", 0)))
        own = self.gt_actions.float()                              # (n, T, action_dim) normalized
        n, horizon, adim = own.shape
        families, candidates = ["own"], [own]
        for k in range(23):
            perm = torch.roll(torch.arange(n), shifts=k + 1)
            candidates.append(own[perm]); families.append("data")
        for scale in (0.25, 0.5, 1.0):
            for _ in range(8):
                candidates.append(own + scale * torch.randn(own.shape, generator=rng)); families.append(f"perturbed_{scale}")
        for _ in range(24):
            candidates.append(torch.randn(own.shape, generator=rng)); families.append("gaussian")
        for _ in range(16):
            candidates.append((2.0 * torch.randn(own.shape, generator=rng)).clamp(-4, 4)); families.append("wide")
        pre = self.data_preprocessor
        obs_0 = move_to_device(pre.transform_obs(self.obs_0), self.device)
        with torch.no_grad():
            z_goal = self.wm.encode_obs_linked(move_to_device(pre.transform_obs(self.obs_g), self.device))
            z_start = self.wm.encode_obs_linked(obs_0)["visual"][:, -1]
        records = []
        for index, (family, act) in enumerate(zip(families, candidates)):
            with torch.no_grad():
                z_pred, _ = self.wm.rollout(obs_0=obs_0, act=act.to(self.device))
                cost = self.objective_fn(z_pred, z_goal).cpu().numpy()
            exec_actions = pre.denormalize_actions(rearrange(act, "b t (f d) -> b (t f) d", f=self.frameskip)).numpy()
            e_obses, e_states = self.env.rollout(self.eval_seed, self.state_0, exec_actions)
            final = e_states[:, -1]
            e_final = {key: arr[:, -1:] for key, arr in e_obses.items()}
            with torch.no_grad():
                z_real = self.wm.encode_obs_linked(move_to_device(pre.transform_obs(e_final), self.device))["visual"][:, -1]
            sq = lambda a, b: (a - b).pow(2).flatten(1).sum(1).cpu().numpy()
            goal = np.asarray(self.state_g)
            angle = np.abs(goal[:, 4] - final[:, 4]); angle = np.minimum(angle, 2 * np.pi - angle)
            records.append({
                "candidate": index, "family": family, "predicted_cost": cost.tolist(),
                "true_position_error": np.linalg.norm(goal[:, :4] - final[:, :4], axis=1).tolist(),
                "true_angle_error": angle.tolist(),
                "agent_outside": (~((final[:, 0] >= 0) & (final[:, 0] <= 512) & (final[:, 1] >= 0) & (final[:, 1] <= 512))).tolist(),
                "forecast_sq_error": sq(z_pred["visual"][:, -1], z_real).tolist(),
                "copy_sq_error": sq(z_start, z_real).tolist(),
                "reached_cost": (z_real - z_goal["visual"][:, -1]).pow(2).flatten(1).mean(1).cpu().numpy().tolist(),
                "action_abs_max": act.abs().flatten(1).amax(1).tolist()})
            print(f"ranking candidate {index + 1}/{len(candidates)} ({family})", flush=True)
        with open("ranking_test.json", "w") as f:
            json.dump({"schema": "ranking_test_v1", "n_starts": n, "horizon": horizon, "records": records,
                       "true_task_distance": "position error (agent and block, px) + angle error * 20 / (pi / 9)"}, f)
        return {"candidates": len(candidates)}

    def perform_planning(self):
        if self.debug_dset_init:
            actions_init = self.gt_actions
        else:
            actions_init = None
        actions, action_len = self.planner.plan(
            obs_0=self.obs_0,
            obs_g=self.obs_g,
            actions=actions_init,
        )
        logs, successes, _, _ = self.evaluator.eval_actions(
            actions.detach(), action_len, save_video=True, filename="output_final"
        )
        self._dump_final_eval_episodes(successes)
        logs = {f"final_eval/{k}": v for k, v in logs.items()}
        self.wandb_run.log(logs)
        logs_entry = {
            key: (
                value.item()
                if isinstance(value, (np.float32, np.int32, np.int64))
                else value
            )
            for key, value in logs.items()
        }
        with open(self.log_filename, "a") as file:
            file.write(json.dumps(logs_entry) + "\n")
        return logs

    def _dump_final_eval_episodes(self, successes):
        results = self.evaluator.last_eval_results
        states = self.evaluator.last_eval_states
        if results is None or states is None:
            raise RuntimeError("Final evaluator did not retain its actual env.eval_state results")
        episodes = []
        shared_metrics = {}
        per_episode = {}
        for key, value in results.items():
            values = np.asarray(value)
            if values.ndim == 0:
                shared_metrics[key] = value
            elif len(values) == len(successes):
                per_episode[key] = values
            else:
                raise ValueError(f"Environment metric {key!r} does not match the final episode count")
        for index, success in enumerate(successes):
            entry = dict(self.goal_panel["selected"][index])
            entry.update({
                "success": bool(success),
                "env_metrics": {key: values[index] for key, values in per_episode.items()},
                "initial_state": states["initial"][index], "goal_state": states["goal"][index],
                "final_state": states["final"][index],
            })
            episodes.append(entry)
        record = {
            "schema_version": 1, "panel_id": self.goal_panel["panel_id"],
            "planning_seed": self.cfg_dict["seed"], "n_evals": len(episodes),
            "state_units": "environment state coordinates; env_metrics retain environment-provided units",
            "episodes": episodes, "shared_env_metrics": shared_metrics,
        }
        Path("final_eval_episodes.json").write_text(json.dumps(_json_value(record), indent=2, allow_nan=False) + "\n")


def load_ckpt(snapshot_path, device):
    with snapshot_path.open("rb") as f:
        payload = torch.load(f, map_location=device, weights_only=False)
    loaded_keys = []
    result = {}
    for k, v in payload.items():
        if k in ALL_MODEL_KEYS:
            loaded_keys.append(k)
            result[k] = v.to(device)
    result["epoch"] = payload["epoch"]
    return result


def load_model(model_ckpt, train_cfg, num_action_repeat, device):
    result = {}
    if model_ckpt.exists():
        result = load_ckpt(model_ckpt, device)
        print(f"Resuming from epoch {result['epoch']}: {model_ckpt}")

    if "encoder" not in result:
        result["encoder"] = hydra.utils.instantiate(
            train_cfg.encoder,
        )
    if "predictor" not in result:
        raise ValueError("Predictor not found in model checkpoint")
    from models.update_mask import validate_update_mask_config
    if "update_mask" in train_cfg or train_cfg.get("protocol_id") == "baseline_reconciliation_v3":
        validate_update_mask_config(result["predictor"], train_cfg.get("update_mask", None),
                                    result["encoder"].emb_dim, train_cfg.action_emb_dim)
    if train_cfg.get("sstab", None) is not None:
        from models.sparse_stabilization import validate_step_predictor
        validate_step_predictor(result["predictor"], OmegaConf.to_container(train_cfg.sstab, resolve=True))

    if train_cfg.has_decoder and "decoder" not in result:
        base_path = os.path.dirname(os.path.abspath(__file__))
        if train_cfg.env.decoder_path is not None:
            decoder_path = os.path.join(base_path, train_cfg.env.decoder_path)
            ckpt = torch.load(decoder_path)
            if isinstance(ckpt, dict):
                result["decoder"] = ckpt["decoder"]
            else:
                result["decoder"] = torch.load(decoder_path)
        else:
            raise ValueError(
                "Decoder path not found in model checkpoint \
                                and is not provided in config"
            )
    elif not train_cfg.has_decoder:
        result["decoder"] = None

    model = hydra.utils.instantiate(
        train_cfg.model,
        encoder=result["encoder"],
        proprio_encoder=result["proprio_encoder"],
        action_encoder=result["action_encoder"],
        predictor=result["predictor"],
        decoder=result["decoder"],
        proprio_dim=train_cfg.proprio_emb_dim,
        action_dim=train_cfg.action_emb_dim,
        concat_dim=train_cfg.concat_dim,
        num_action_repeat=num_action_repeat,
        num_proprio_repeat=train_cfg.num_proprio_repeat,
        action_conditioning=train_cfg.get("action_conditioning", "concat"),
        regularizer=None,
        reg_weight=0.0,
        detach_target=train_cfg.get("detach_target", True),
        link=result.get("link", None),
        residual=train_cfg.get("residual", False),  # IS-ΔWM: rollout z_{t+1} = z_t + h(pred)
        update_reg_input=train_cfg.get("update_reg_input", "final"),
        update_reg_scale=train_cfg.get("update_reg_scale", 1.0),
        mask_cost_mode=train_cfg.get("mask_cost_mode", "expected_l0"),
        mask_target_activity=train_cfg.get("mask_target_activity", None),
        # sparse stabilization: rollout copies tokens with p < 0.5 inside the saved predictor and
        # never moves numbers whose usage gate is closed; the loss terms are unused here
        sstab=OmegaConf.to_container(train_cfg.sstab, resolve=True) if train_cfg.get("sstab", None) is not None else None,
    )
    model.to(device)
    # Planning uses deterministic hard-concrete gates. eval keeps autograd enabled
    # for the action gradients needed by the gradient-based planner.
    model.eval()
    return model


class DummyWandbRun:
    def __init__(self):
        self.mode = "disabled"

    def log(self, *args, **kwargs):
        pass

    def watch(self, *args, **kwargs):
        pass

    def config(self, *args, **kwargs):
        pass

    def finish(self):
        pass


def planning_main(cfg_dict):
    output_dir = cfg_dict["saved_folder"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_base_path = cfg_dict["ckpt_base_path"]
    model_path = f"{ckpt_base_path}/outputs/{cfg_dict['model_name']}/"
    with open(os.path.join(model_path, "hydra.yaml"), "r") as f:
        model_cfg = OmegaConf.load(f)

    if cfg_dict["wandb_logging"]:
        wandb_run = wandb.init(
            project=f"InfoJEPA_eval_{model_cfg.env.name}", config=cfg_dict
        )
        wandb.run.name = "{}".format(output_dir.split("plan_outputs/")[-1])
    else:
        wandb_run = None

    seed(cfg_dict["seed"])
    _, dset = hydra.utils.call(
        model_cfg.env.dataset,
        num_hist=model_cfg.num_hist,
        num_pred=model_cfg.num_pred,
        frameskip=model_cfg.frameskip,
    )
    dset = dset["valid"]

    num_action_repeat = model_cfg.num_action_repeat
    model_ckpt = (
        Path(model_path) / "checkpoints" / f"model_{cfg_dict['model_epoch']}.pth"
    )
    if cfg_dict.get("checkpoint_path"):
        model_ckpt = Path(cfg_dict["checkpoint_path"]).resolve(strict=True)
        payload = torch.load(model_ckpt, map_location="cpu", weights_only=False)
        from scripts.baseline_reconciliation_training import config_identity
        if payload.get("config_sha256") != config_identity(model_cfg):
            raise ValueError("Explicit checkpoint does not match its saved training configuration")
        if payload.get("checkpoint_kind") not in ("diagnostic", "epoch_boundary_v3", "completed_epoch"):
            raise ValueError("Explicit evaluation requires a documented checkpoint kind")
        del payload
    model = load_model(model_ckpt, model_cfg, num_action_repeat, device=device)
    if cfg_dict.get("zero_update_control", False):
        if not model.residual:
            raise ValueError("The zero-update control requires a residual model")
        import types
        def zero_next(self, emb, act_emb_all):
            return emb[:, -1:]
        model._predict_next_adaln = types.MethodType(zero_next, model)

    # use dummy vector env for wall and deformable envs
    if model_cfg.env.name == "wall" or model_cfg.env.name == "deformable_env":
        from env.serial_vector_env import SerialVectorEnv
        env = SerialVectorEnv(
            [
                gym.make(
                    model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs
                )
                for _ in range(cfg_dict["n_evals"])
            ]
        )
    else:
        env = SubprocVectorEnv(
            [
                lambda: gym.make(
                    model_cfg.env.name, *model_cfg.env.args, **model_cfg.env.kwargs
                )
                for _ in range(cfg_dict["n_evals"])
            ]
        )

    plan_workspace = PlanWorkspace(
        cfg_dict=cfg_dict,
        wm=model,
        dset=dset,
        env=env,
        env_name=model_cfg.env.name,
        frameskip=model_cfg.frameskip,
        wandb_run=wandb_run,
    )

    if cfg_dict.get("ranking_test", False):
        return plan_workspace.ranking_test()
    logs = plan_workspace.perform_planning()
    return logs


@hydra.main(config_path="conf", config_name="plan")
def main(cfg: OmegaConf):
    with open_dict(cfg):
        cfg["saved_folder"] = os.getcwd()
        log.info(f"Planning result saved dir: {cfg['saved_folder']}")
    cfg_dict = cfg_to_dict(cfg)
    # The legacy converter joins top-level lists for naming. Exclusions must
    # retain their list type, including paths containing commas or spaces.
    if OmegaConf.is_list(cfg.get("goal_exclusion_files")):
        cfg_dict["goal_exclusion_files"] = OmegaConf.to_container(cfg.goal_exclusion_files, resolve=True)
    cfg_dict["wandb_logging"] = True
    planning_main(cfg_dict)


if __name__ == "__main__":
    main()
