"""Distributional Soft Actor-Critic policy for battery dispatch.

Faithful but compact implementation of the risk-sensitive DSAC framework from
Ma et al. and from the user's MPS dissertation:

    - actor network outputs a categorical distribution over {charge, hold, discharge}
    - critic network outputs N quantiles of the return distribution per action
    - risk-adjusted action selection picks the action with the best τ_risk quantile
    - Huber-quantile loss trains the critic; soft target networks for stability
    - entropy regularisation encourages exploration during training

It plugs into the existing ``DispatchPolicy`` interface, so the backtester,
ablation harness, monitoring, and API all keep working. The training loop is
deliberately light so the demo runs in a couple of minutes on CPU; scaling the
hyperparameters up is a one-line change.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from nz_battery_dispatch.policy.constraints import clip_power_to_constraints, next_soc
from nz_battery_dispatch.policy.explain import build_reason_codes
from nz_battery_dispatch.policy.interfaces import DispatchPolicy

ACTIONS = ("charge", "hold", "discharge")
ACTION_SIGN = {"charge": 1, "hold": 0, "discharge": -1}


# --------------------------------- networks --------------------------------- #


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DistributionalCritic(nn.Module):
    """Outputs (n_actions × n_quantiles) for each input state."""

    def __init__(self, state_dim: int, n_actions: int, n_quantiles: int, hidden: int = 128):
        super().__init__()
        self.n_actions = n_actions
        self.n_quantiles = n_quantiles
        self.net = MLP(state_dim, n_actions * n_quantiles, hidden=hidden)

    def forward(self, state: Tensor) -> Tensor:
        out = self.net(state)
        return out.view(-1, self.n_actions, self.n_quantiles)


class Actor(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = MLP(state_dim, n_actions, hidden=hidden)

    def forward(self, state: Tensor) -> Tensor:
        return torch.softmax(self.net(state), dim=-1)


# --------------------------------- config ---------------------------------- #


@dataclass
class DSACConfig:
    n_quantiles: int = 21
    hidden: int = 128
    gamma: float = 0.99
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    tau_soft_update: float = 0.005
    alpha_entropy: float = 0.05
    batch_size: int = 128
    buffer_size: int = 20_000
    # Risk parameter in [0,1]: 0=aggressive (upper tail), 1=conservative (lower tail).
    risk_level: float = 0.5
    episodes: int = 30
    steps_per_episode: int = 168  # one week per episode
    updates_per_step: int = 1
    warmup_steps: int = 500
    seed: int = 42


# --------------------------------- environment ---------------------------------- #


class BatteryEnv:
    """Minimal environment built from a scored forecast dataframe.

    State = [soc, price, p10, p50, p90, interval_width, hour, reserve_price,
             availability_factor, latency_flag].
    Action ∈ {0=charge, 1=hold, 2=discharge}. Reward is net revenue under the
    same grid-side energy convention as the simulator.
    """

    STATE_FEATURES = (
        "soc",
        "price",
        "pred_p10",
        "pred_p50",
        "pred_p90",
        "interval_width",
        "hour",
        "reserve_price",
        "availability_factor",
        "latency_flag",
    )

    def __init__(self, scored_df: pd.DataFrame, config: dict):
        self.df = scored_df.reset_index(drop=True).copy()
        self.config = config
        self.battery = config["battery"]
        self.max_index = len(self.df) - 1
        self.reset()

    @property
    def state_dim(self) -> int:
        return len(self.STATE_FEATURES)

    @property
    def n_actions(self) -> int:
        return 3

    def reset(self, start_index: int | None = None) -> np.ndarray:
        self.soc = float(self.battery["initial_soc"])
        if start_index is None:
            start_index = 0
        self.index = max(0, min(start_index, self.max_index - 1))
        self._previous_signed = 0.0
        return self._observe()

    def _observe(self) -> np.ndarray:
        row = self.df.iloc[self.index]
        values = [
            self.soc,
            float(row.get("price", 0.0)),
            float(row.get("pred_p10", 0.0)),
            float(row.get("pred_p50", 0.0)),
            float(row.get("pred_p90", 0.0)),
            float(row.get("interval_width", 0.0)),
            float(row.get("hour", 0.0)),
            float(row.get("reserve_price", 0.0)),
            float(row.get("availability_factor", 1.0)),
            float(row.get("latency_flag", 0)),
        ]
        return np.asarray(values, dtype=np.float32)

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        action = ACTIONS[action_idx]
        sign = ACTION_SIGN[action]
        row = self.df.iloc[self.index]
        price = float(row["price"])

        effective_power = float(self.battery["power_mw"])
        # SoC-aware sizing, identical logic to the rule-based engine.
        capacity = float(self.battery["capacity_mwh"])
        charge_eff = float(self.battery["charge_efficiency"])
        discharge_eff = float(self.battery["discharge_efficiency"])
        charge_headroom = max(0.0, (self.battery["max_soc"] - self.soc) * capacity / charge_eff)
        discharge_headroom = max(0.0, (self.soc - self.battery["min_soc"]) * capacity * discharge_eff)
        base = effective_power * 0.7
        if action == "charge":
            energy = min(base, charge_headroom)
        elif action == "discharge":
            energy = min(base, discharge_headroom)
        else:
            energy = 0.0
        signed_energy = sign * energy

        clipped = clip_power_to_constraints(
            requested_mw=signed_energy,
            power_mw=effective_power,
            transmission_limit_mw=float(row.get("transmission_limit_mw", effective_power)),
            availability_factor=float(row.get("availability_factor", 1.0)),
            previous_mw=self._previous_signed,
            max_ramp_mw=self.battery.get("max_ramp_mw"),
        )

        if clipped > 0:
            arbitrage = -price * clipped
        elif clipped < 0:
            arbitrage = price * abs(clipped)
        else:
            arbitrage = 0.0
        deg_cost = abs(clipped) * float(self.battery["degradation_cost_per_mwh"])
        op_penalty = float(self.battery["operating_penalty_per_action"]) if action != "hold" else 0.0
        reward = arbitrage - deg_cost - op_penalty

        new_soc = next_soc(self.soc, clipped, capacity, charge_eff, discharge_eff)
        if new_soc < self.battery["min_soc"] or new_soc > self.battery["max_soc"]:
            # Guardrail: revert to hold.
            reward -= op_penalty
            clipped = 0.0
            new_soc = self.soc
            action = "hold"

        self.soc = float(new_soc)
        self._previous_signed = clipped
        self.index += 1
        done = self.index >= self.max_index
        info = {"action": action, "signed_energy": clipped, "reward": reward}
        return self._observe(), float(reward), done, info


# --------------------------------- DSAC agent --------------------------------- #


class DSACAgent(DispatchPolicy):
    """Distributional SAC with risk-adjusted action selection."""

    def __init__(self, config: DSACConfig | None = None, battery_cfg: dict | None = None,
                 policy_cfg: dict | None = None):
        self.config = config or DSACConfig()
        self.battery_cfg = battery_cfg or {}
        self.policy_cfg = policy_cfg or {}
        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        # Lazy-initialised once we see the first state.
        self.state_dim: int | None = None
        self.actor: Actor | None = None
        self.critic: DistributionalCritic | None = None
        self.target_critic: DistributionalCritic | None = None
        self.actor_opt: torch.optim.Optimizer | None = None
        self.critic_opt: torch.optim.Optimizer | None = None
        self.buffer: deque = deque(maxlen=self.config.buffer_size)
        self.device = torch.device("cpu")
        # Uniform quantile targets τ_i = (i + 0.5) / N
        self.tau_grid = torch.tensor(
            [(i + 0.5) / self.config.n_quantiles for i in range(self.config.n_quantiles)],
            dtype=torch.float32,
        )
        self.trained = False

    # ---------- initialisation ---------- #

    def _init_networks(self, state_dim: int) -> None:
        if self.actor is not None:
            return
        self.state_dim = state_dim
        n_actions = 3
        self.actor = Actor(state_dim, n_actions, self.config.hidden).to(self.device)
        self.critic = DistributionalCritic(
            state_dim, n_actions, self.config.n_quantiles, self.config.hidden
        ).to(self.device)
        self.target_critic = DistributionalCritic(
            state_dim, n_actions, self.config.n_quantiles, self.config.hidden
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.config.lr_critic)

    # ---------- risk mapping ---------- #

    def _risk_quantile_index(self) -> int:
        # risk_level=0 -> pick upper tail (index ≈ 0.7 * N), =1 -> lower tail.
        risk = float(np.clip(self.config.risk_level, 0.0, 1.0))
        tau = 0.5 + 0.5 * (1 - 2 * risk) * 0.8  # in [0.1, 0.9]
        return int(np.clip(round(tau * self.config.n_quantiles - 0.5), 0, self.config.n_quantiles - 1))

    # ---------- training ---------- #

    def train(self, env: BatteryEnv) -> dict[str, float]:
        self._init_networks(env.state_dim)
        assert self.actor and self.critic and self.target_critic

        episode_rewards: list[float] = []
        global_step = 0
        huber = nn.SmoothL1Loss(reduction="none")

        for episode in range(self.config.episodes):
            start = random.randint(0, max(0, env.max_index - self.config.steps_per_episode - 1))
            state = env.reset(start_index=start)
            ep_reward = 0.0

            for _step in range(self.config.steps_per_episode):
                state_t = torch.from_numpy(state).float().unsqueeze(0)
                if global_step < self.config.warmup_steps:
                    action_idx = random.randint(0, 2)
                else:
                    with torch.no_grad():
                        probs = self.actor(state_t).squeeze(0).numpy()
                    action_idx = int(np.random.choice(3, p=probs))

                next_state, reward, done, _ = env.step(action_idx)
                self.buffer.append((state, action_idx, reward, next_state, float(done)))
                state = next_state
                ep_reward += reward
                global_step += 1

                # -------- updates -------- #
                if len(self.buffer) >= self.config.batch_size:
                    for _ in range(self.config.updates_per_step):
                        self._update_step(huber)

                if done:
                    break

            episode_rewards.append(ep_reward)

        self.trained = True
        return {
            "mean_episode_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            "final_episode_reward": float(episode_rewards[-1]) if episode_rewards else 0.0,
            "total_steps": float(global_step),
        }

    def _update_step(self, huber: nn.SmoothL1Loss) -> None:
        assert self.actor and self.critic and self.target_critic
        batch = random.sample(self.buffer, self.config.batch_size)
        states = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32)
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        next_states = torch.tensor(np.stack([b[3] for b in batch]), dtype=torch.float32)
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        # Scale rewards so learning is stable with electricity-price magnitudes.
        rewards_scaled = rewards * 1e-3

        # -- critic update -- #
        with torch.no_grad():
            next_probs = self.actor(next_states)  # (B, A)
            next_q_dist = self.target_critic(next_states)  # (B, A, N)
            # Expected next distribution over actions weighted by policy + entropy.
            next_mix = (next_probs.unsqueeze(-1) * next_q_dist).sum(dim=1)  # (B, N)
            log_probs = torch.log(next_probs + 1e-8)
            entropy_bonus = -self.config.alpha_entropy * (next_probs * log_probs).sum(dim=1, keepdim=True)
            target_dist = rewards_scaled.unsqueeze(-1) + self.config.gamma * (1 - dones.unsqueeze(-1)) * (next_mix + entropy_bonus)

        q_dist = self.critic(states)  # (B, A, N)
        q_taken = q_dist.gather(1, actions.view(-1, 1, 1).expand(-1, 1, self.config.n_quantiles)).squeeze(1)  # (B, N)

        # Huber-quantile loss (Dabney et al. 2018)
        diff = target_dist.unsqueeze(1) - q_taken.unsqueeze(2)  # (B, N, N)
        tau = self.tau_grid.view(1, -1, 1)
        huber_loss = huber(q_taken.unsqueeze(2).expand_as(diff), target_dist.unsqueeze(1).expand_as(diff))
        loss_critic = (torch.abs(tau - (diff < 0).float()) * huber_loss).mean()

        self.critic_opt.zero_grad()
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        # -- actor update (risk-adjusted) -- #
        probs = self.actor(states)  # (B, A)
        log_probs = torch.log(probs + 1e-8)
        with torch.no_grad():
            q_dist_det = self.critic(states)
            q_risk = q_dist_det[:, :, self._risk_quantile_index()]  # (B, A)
        actor_loss = -(probs * (q_risk + self.config.alpha_entropy * (-log_probs))).sum(dim=1).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        # -- soft target update -- #
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.mul_(1 - self.config.tau_soft_update).add_(self.config.tau_soft_update * p)

    # ---------- inference ---------- #

    def _state_from_row(self, row: pd.Series, soc: float) -> np.ndarray:
        return np.asarray(
            [
                soc,
                float(row.get("price", 0.0)),
                float(row.get("pred_p10", 0.0)),
                float(row.get("pred_p50", 0.0)),
                float(row.get("pred_p90", 0.0)),
                float(row.get("interval_width", 0.0)),
                float(row.get("hour", 0.0)),
                float(row.get("reserve_price", 0.0)),
                float(row.get("availability_factor", 1.0)),
                float(row.get("latency_flag", 0)),
            ],
            dtype=np.float32,
        )

    def decide(self, row: pd.Series, state: Any) -> dict:
        """Implements the DispatchPolicy interface for drop-in backtesting."""
        soc = float(getattr(state, "soc", state["soc"] if isinstance(state, dict) else 0.5))
        previous = float(getattr(state, "previous_signed_mw", 0.0))
        s_np = self._state_from_row(row, soc)
        if self.critic is None:
            # Policy not trained yet -> conservative hold.
            return self._package_decision("hold", 0.0, 0.0, soc, 0.5, row, previous, warning=True)

        s_t = torch.from_numpy(s_np).unsqueeze(0)
        self.critic.eval()
        self.actor.eval()
        with torch.no_grad():
            q_dist = self.critic(s_t).squeeze(0).cpu().numpy()  # (A, N)
        q_risk = q_dist[:, self._risk_quantile_index()]
        action_idx = int(np.argmax(q_risk))
        action = ACTIONS[action_idx]

        # Confidence proxy: relative margin of the chosen action over runner-up.
        sorted_q = np.sort(q_risk)
        margin = (sorted_q[-1] - sorted_q[-2]) / (abs(sorted_q[-1]) + 1e-3)
        confidence = float(np.clip(0.5 + 0.5 * math.tanh(margin), 0.05, 0.95))

        battery = self.battery_cfg
        capacity = float(battery.get("capacity_mwh", 150.0))
        charge_eff = float(battery.get("charge_efficiency", 0.95))
        discharge_eff = float(battery.get("discharge_efficiency", 0.95))
        power = float(battery.get("power_mw", 50.0))
        charge_headroom = max(0.0, (battery.get("max_soc", 0.95) - soc) * capacity / charge_eff)
        discharge_headroom = max(0.0, (soc - battery.get("min_soc", 0.1)) * capacity * discharge_eff)
        base = power * 0.7
        if action == "charge":
            energy = min(base, charge_headroom)
        elif action == "discharge":
            energy = min(base, discharge_headroom)
        else:
            energy = 0.0

        return self._package_decision(action, energy, 0.0, soc, confidence, row, previous)

    def _package_decision(self, action: str, energy: float, reserve_mw: float, soc: float,
                          confidence: float, row: pd.Series, previous: float, warning: bool = False) -> dict:
        battery = self.battery_cfg
        policy_cfg = self.policy_cfg
        signed = ACTION_SIGN[action] * abs(energy)
        clipped = clip_power_to_constraints(
            requested_mw=signed,
            power_mw=float(battery.get("power_mw", 50.0)),
            transmission_limit_mw=float(row.get("transmission_limit_mw", 1e6)),
            availability_factor=float(row.get("availability_factor", 1.0)),
            previous_mw=previous,
            max_ramp_mw=battery.get("max_ramp_mw"),
        )
        new_soc = next_soc(
            soc,
            clipped,
            float(battery.get("capacity_mwh", 150.0)),
            float(battery.get("charge_efficiency", 0.95)),
            float(battery.get("discharge_efficiency", 0.95)),
        )
        reason_codes = build_reason_codes(
            action=action,
            current_price=float(row.get("price", 0.0)),
            p10=float(row.get("pred_p10", 0.0)),
            p50=float(row.get("pred_p50", 0.0)),
            p90=float(row.get("pred_p90", 0.0)),
            soc=soc,
            reserve_price=float(row.get("reserve_price", 0.0)),
            uncertainty_threshold=float(policy_cfg.get("high_uncertainty_spread", 35.0)),
            reserve_threshold=float(policy_cfg.get("reserve_price_threshold", 35.0)),
        )
        reason_codes.append("POLICY_DSAC")
        if warning:
            reason_codes.append("DSAC_NOT_TRAINED")
        if new_soc < battery.get("min_soc", 0.1) or new_soc > battery.get("max_soc", 0.95):
            reason_codes.append("SOC_GUARDRAIL_OVERRIDE")
            clipped = 0.0
            new_soc = soc
            action = "hold"

        return {
            "action": action,
            "energy_mw": round(abs(clipped), 4),
            "signed_energy_mw": round(clipped, 4),
            "reserve_mw": round(reserve_mw, 4),
            "confidence": round(confidence, 4),
            "risk_level": f"dsac_risk_{self.config.risk_level:.2f}",
            "fallback_used": False,
            "reason_codes": reason_codes,
            "next_soc": round(new_soc, 4),
        }

    # ---------- persistence ---------- #

    def save(self, path: str | Path) -> None:
        if self.actor is None or self.critic is None:
            raise RuntimeError("save() called before train().")
        torch.save(
            {
                "config": self.config,
                "battery_cfg": self.battery_cfg,
                "policy_cfg": self.policy_cfg,
                "state_dim": self.state_dim,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path) -> "DSACAgent":
        payload = torch.load(str(path), weights_only=False)
        agent = cls(
            config=payload["config"],
            battery_cfg=payload["battery_cfg"],
            policy_cfg=payload["policy_cfg"],
        )
        agent._init_networks(payload["state_dim"])
        agent.actor.load_state_dict(payload["actor"])
        agent.critic.load_state_dict(payload["critic"])
        agent.target_critic.load_state_dict(payload["critic"])
        agent.trained = True
        return agent
