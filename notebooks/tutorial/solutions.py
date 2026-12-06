"""Reference answers for the exercises whose code later cells depend on (notebooks 05-08).

Try the exercise in the notebook first: each notebook's Answers section shows these and explains them.
The demo cells use them as a fallback, so the notebooks run from top to bottom before the exercises are done.
"""
from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------- notebook 05: DQN, QR-DQN
class ReplayBuffer:
    """Fixed-size ring buffer of transitions (obs, action, reward, next_obs, terminated)."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.pos, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {k: torch.as_tensor(getattr(self, k)[idx])
                for k in ("obs", "actions", "rewards", "next_obs", "terminated")}


def dqn_targets(rewards, next_q_target, terminated, gamma, next_q_online=None):
    """y = r + gamma * (1 - terminated) * Q_target(s', a*), with a* = argmax Q_target (DQN)
    or argmax Q_online (Double DQN, when next_q_online is given)."""
    if next_q_online is None:
        best = next_q_target.max(dim=1).values
    else:
        a_star = next_q_online.argmax(dim=1, keepdim=True)
        best = next_q_target.gather(1, a_star).squeeze(1)
    return rewards + gamma * (1.0 - terminated) * best


def quantile_huber_loss(current, target, kappa: float = 1.0):
    """current: (B, N) predicted quantiles of Z(s, a); target: (B, M) target samples r + gamma Z(s', a*).
    Quantile regression with a Huber kernel, summed over the N quantiles, averaged over batch and targets."""
    n = current.shape[1]
    tau = (torch.arange(n, dtype=torch.float32) + 0.5) / n               # quantile midpoints
    delta = target.unsqueeze(1) - current.unsqueeze(2)                   # (B, N, M)
    absd = delta.abs()
    huber = torch.where(absd > kappa, kappa * (absd - 0.5 * kappa), 0.5 * delta ** 2)
    weight = (tau.view(1, -1, 1) - (delta.detach() < 0).float()).abs()
    return (weight * huber / kappa).sum(dim=1).mean()


# ---------------------------------------------------------------- notebook 06: PPO
def gae(rewards, values, next_value, dones, gamma, lam):
    """Generalised advantage estimation over a rollout of T steps x N envs (torch tensors).

    rewards, values, dones: (T, N); dones[t] = 1 if the episode ended at step t. next_value: (N,), V of the
    observation after the last step. Returns (advantages, returns), returns = advantages + values."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


def ppo_policy_loss(new_logp, old_logp, adv, clip=0.2):
    """Clipped surrogate objective, as a loss to minimise."""
    ratio = (new_logp - old_logp).exp()
    return -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
