import torch
import hydra
import copy
import numpy as np
from einops import rearrange, repeat
from utils import slice_trajdict_with_t
from .base_planner import BasePlanner


class MPCPlanner(BasePlanner):
    """
    an online planner so feedback from env is allowed
    """

    def __init__(
        self,
        max_iter,
        n_taken_actions,
        sub_planner,
        wm,
        env,  # for online exec
        action_dim,
        objective_fn,
        preprocessor,
        evaluator,
        wandb_run,
        logging_prefix="mpc",
        log_filename="logs.json",
        audit=False,
        **kwargs,
    ):
        super().__init__(
            wm,
            action_dim,
            objective_fn,
            preprocessor,
            evaluator,
            wandb_run,
            log_filename,
        )
        self.env = env
        self.max_iter = np.inf if max_iter is None else max_iter
        self.n_taken_actions = n_taken_actions
        self.logging_prefix = logging_prefix
        sub_planner["_target_"] = sub_planner["target"]
        self.sub_planner = hydra.utils.instantiate(
            sub_planner,
            wm=self.wm,
            action_dim=self.action_dim,
            objective_fn=self.objective_fn,
            preprocessor=self.preprocessor,
            evaluator=self.evaluator,  # evaluator is shared for mpc and sub_planner
            wandb_run=self.wandb_run,
            log_filename=None,
        )
        # audit: at every replanning step, compare the model's forecast for the plan it chose with the frame
        # actually reached after executing it (written to forecast_audit.json)
        self.audit = audit
        self.audit_records = []
        self.is_success = None
        self.action_len = None  # keep track of the step each traj reaches success
        self.iter = 0
        self.planned_actions = []

    def _apply_success_mask(self, actions):
        device = actions.device
        mask = torch.tensor(self.is_success).bool()
        actions[mask] = 0
        masked_actions = rearrange(
            actions[mask], "... (f d) -> ... f d", f=self.evaluator.frameskip
        )
        masked_actions = self.preprocessor.normalize_actions(masked_actions.cpu())
        masked_actions = rearrange(masked_actions, "... f d -> ... (f d)")
        actions[mask] = masked_actions.to(device)
        return actions

    def _audit_forecast(self, cur_obs_0, obs_g, actions):
        from utils import move_to_device
        to_model = lambda obs: move_to_device(self.preprocessor.transform_obs(obs), self.device)
        with torch.no_grad():
            z_pred = self.wm.rollout(obs_0=to_model(cur_obs_0), act=actions)[0]["visual"]   # (b, n0 + T, p, d)
            z_goal = self.wm.encode_obs_linked(to_model(obs_g))["visual"]
        horizon = actions.shape[1]
        start = z_pred.shape[1] - 1 - horizon                  # index of the last observed frame
        taken = actions[:, : self.n_taken_actions]
        return {"z_start": z_pred[:, start], "z_after_taken": z_pred[:, start + self.n_taken_actions],
                "z_goal": z_goal[:, -1], "planned_cost": (z_pred[:, -1] - z_goal[:, -1]).pow(2).flatten(1).mean(1),
                "action_abs_max": taken.abs().flatten(1).amax(1), "action_rms": taken.pow(2).flatten(1).mean(1).sqrt(),
                "active": ~torch.tensor(self.is_success)}

    def _audit_outcome(self, before, e_final_obs, e_final_state, successes):
        import json
        from utils import move_to_device
        obs = move_to_device(self.preprocessor.transform_obs(e_final_obs), self.device)
        with torch.no_grad():
            z_real = self.wm.encode_obs_linked(obs)["visual"][:, -1]
        sq = lambda a, b: (a - b).pow(2).flatten(1).sum(1).cpu().tolist()
        self.audit_records.append({
            "iter": self.iter, "n_taken_actions": self.n_taken_actions, "active": before["active"].tolist(),
            "forecast_sq_error": sq(before["z_after_taken"], z_real), "copy_sq_error": sq(before["z_start"], z_real),
            "planned_cost": before["planned_cost"].cpu().tolist(),
            "start_cost": (before["z_start"] - before["z_goal"]).pow(2).flatten(1).mean(1).cpu().tolist(),
            "reached_cost": (z_real - before["z_goal"]).pow(2).flatten(1).mean(1).cpu().tolist(),
            "action_abs_max": before["action_abs_max"].cpu().tolist(), "action_rms": before["action_rms"].cpu().tolist(),
            "reached_state": np.asarray(e_final_state).tolist(), "success_after": np.asarray(successes).tolist(),
            "definition": "forecast_sq_error: squared distance between the model's forecast after the executed actions "
                          "and the encoding of the frame actually reached; copy_sq_error: the same for 'no change'; "
                          "costs are the planner's mean squared distance to the goal encoding (planned: at the horizon)"})
        with open("forecast_audit.json", "w") as f:
            json.dump(self.audit_records, f)

    def plan(self, obs_0, obs_g, actions=None):
        """
        actions is NOT used
        Returns:
            actions: (B, T, action_dim) torch.Tensor
        """
        n_evals = obs_0["visual"].shape[0]
        self.is_success = np.zeros(n_evals, dtype=bool)
        self.action_len = np.full(n_evals, np.inf)
        init_obs_0, init_state_0 = self.evaluator.get_init_cond()

        cur_obs_0 = obs_0
        memo_actions = None
        while not np.all(self.is_success) and self.iter < self.max_iter:
            self.sub_planner.logging_prefix = f"plan_{self.iter}"
            actions, _ = self.sub_planner.plan(
                obs_0=cur_obs_0,
                obs_g=obs_g,
                actions=memo_actions,
            )  # (b, t, act_dim)
            taken_actions = actions.detach()[:, : self.n_taken_actions]
            self._apply_success_mask(taken_actions)
            memo_actions = actions.detach()[:, self.n_taken_actions :]
            self.planned_actions.append(taken_actions)
            if self.audit:
                audit_before = self._audit_forecast(cur_obs_0, obs_g, actions.detach())

            print(f"MPC iter {self.iter} Eval ------- ")
            action_so_far = torch.cat(self.planned_actions, dim=1)
            self.evaluator.assign_init_cond(
                obs_0=init_obs_0,
                state_0=init_state_0,
            )
            logs, successes, e_obses, e_states = self.evaluator.eval_actions(
                action_so_far,
                self.action_len,
                filename=f"plan{self.iter}",
                save_video=True,
            )
            new_successes = successes & ~self.is_success  # Identify new successes
            self.is_success = (
                self.is_success | successes
            )  # Update overall success status
            self.action_len[new_successes] = (
                (self.iter + 1) * self.n_taken_actions
            )  # Update only for the newly successful trajectories

            print("self.is_success: ", self.is_success)
            logs = {f"{self.logging_prefix}/{k}": v for k, v in logs.items()}
            logs.update({"step": self.iter + 1})
            self.wandb_run.log(logs)
            self.dump_logs(logs)

            e_final_obs = slice_trajdict_with_t(e_obses, start_idx=-1)
            if self.audit:
                self._audit_outcome(audit_before, e_final_obs, e_states[:, -1], successes)
            cur_obs_0 = e_final_obs
            e_final_state = e_states[:, -1]
            self.evaluator.assign_init_cond(
                obs_0=e_final_obs,
                state_0=e_final_state,
            )
            self.iter += 1
            self.sub_planner.logging_prefix = f"plan_{self.iter}"

        planned_actions = torch.cat(self.planned_actions, dim=1)
        self.evaluator.assign_init_cond(
            obs_0=init_obs_0,
            state_0=init_state_0,
        )

        return planned_actions, self.action_len
