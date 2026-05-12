from __future__ import annotations
from dataclasses import dataclass
import random
import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F
from models import DQN, DuelingDQN
from replay_buffer import ReplayBuffer, PrioritizedNStepReplayBuffer

@dataclass
class DQNConfig:
    gamma: float = 0.9
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 10000
    target_update_freq: int = 50
    hidden_dim: int = 128
    loss: str = "huber"  # huber or mse
    grad_clip: float | None = None

    # Rainbow-lite options
    n_step: int = 3
    per_alpha: float = 0.6
    per_beta: float = 0.4
    per_beta_increment: float = 1e-4

class BaseDQNAgent:
    def __init__(self, state_dim: int, action_dim: int, config: DQNConfig, device: str = "cpu", dueling: bool = False, double: bool = False, seed: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(device)
        self.double = double
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model_cls = DuelingDQN if dueling else DQN
        self.online_net = model_cls(state_dim, action_dim, config.hidden_dim).to(self.device)
        self.target_net = model_cls(state_dim, action_dim, config.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.buffer = ReplayBuffer(config.buffer_size, seed=seed)
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.lr)
        self.scheduler = None
        self.loss_fn = nn.SmoothL1Loss() if config.loss == "huber" else nn.MSELoss()
        self.train_steps = 0

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online_net(x).argmax(dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def update(self) -> float | None:
        if len(self.buffer) < self.config.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.buffer.sample(self.config.batch_size, self.device)
        q_pred = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            if self.double:
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.config.gamma * next_q * (1.0 - dones)
        loss = self.loss_fn(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.train_steps += 1
        if self.train_steps % self.config.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        return float(loss.item())

    def save(self, path: str):
        torch.save({"online_net": self.online_net.state_dict(), "config": self.config.__dict__}, path)

class NaiveDQNAgent(BaseDQNAgent):
    def __init__(self, state_dim, action_dim, config, device="cpu", seed=0):
        super().__init__(state_dim, action_dim, config, device, dueling=False, double=False, seed=seed)

class DoubleDQNAgent(BaseDQNAgent):
    def __init__(self, state_dim, action_dim, config, device="cpu", seed=0):
        super().__init__(state_dim, action_dim, config, device, dueling=False, double=True, seed=seed)

class DuelingDQNAgent(BaseDQNAgent):
    def __init__(self, state_dim, action_dim, config, device="cpu", seed=0):
        super().__init__(state_dim, action_dim, config, device, dueling=True, double=False, seed=seed)

class RainbowDQNAgent(BaseDQNAgent):
    """Rainbow-lite DQN for the HW3 bonus.

    Implemented components:
    1. Double DQN target
    2. Dueling network architecture
    3. Prioritized Experience Replay
    4. N-step return
    5. Huber loss + importance-sampling weights
    6. Optional gradient clipping and LR scheduler from train.py

    Not included: Distributional DQN and NoisyNet. Therefore, report this as
    "Rainbow-lite" or "Rainbow-inspired DQN" rather than full Rainbow.
    """
    def __init__(self, state_dim, action_dim, config, device="cpu", seed=0):
        super().__init__(state_dim, action_dim, config, device, dueling=True, double=True, seed=seed)
        self.buffer = PrioritizedNStepReplayBuffer(
            capacity=config.buffer_size,
            seed=seed,
            alpha=config.per_alpha,
            beta=config.per_beta,
            beta_increment=config.per_beta_increment,
            n_step=config.n_step,
            gamma=config.gamma,
        )
        # Per-sample loss is needed for PER importance weights.
        self.loss_fn_none = nn.SmoothL1Loss(reduction="none") if config.loss == "huber" else nn.MSELoss(reduction="none")

    def update(self) -> float | None:
        if len(self.buffer) < self.config.batch_size:
            return None
        states, actions, rewards, next_states, dones, indices, weights = self.buffer.sample(self.config.batch_size, self.device)

        q_pred = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            # Double DQN: online network selects action, target network evaluates it.
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions)
            gamma_n = self.config.gamma ** self.config.n_step
            target = rewards + gamma_n * next_q * (1.0 - dones)

        td_errors = target - q_pred
        per_sample_loss = self.loss_fn_none(q_pred, target)
        loss = (weights * per_sample_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip)
        self.optimizer.step()

        self.buffer.update_priorities(indices, td_errors)

        self.train_steps += 1
        if self.train_steps % self.config.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        return float(loss.item())
