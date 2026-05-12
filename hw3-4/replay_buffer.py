from __future__ import annotations
from collections import deque
import random
from typing import Deque, Tuple, List
import numpy as np
import torch

Transition = Tuple[np.ndarray, int, float, np.ndarray, bool]

class ReplayBuffer:
    def __init__(self, capacity: int = 10000, seed: int | None = None) -> None:
        self.buffer: Deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, device: torch.device):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedNStepReplayBuffer:
    """Prioritized Experience Replay + N-step return buffer for Rainbow-lite DQN.

    This buffer stores transitions with priority, samples high-TD-error transitions more often,
    and converts one-step transitions into n-step transitions before storage.
    """
    def __init__(
        self,
        capacity: int = 10000,
        seed: int | None = None,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 1e-4,
        eps: float = 1e-6,
        n_step: int = 3,
        gamma: float = 0.9,
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.eps = eps
        self.n_step = n_step
        self.gamma = gamma
        self.rng = random.Random(seed)

        self.buffer: List[Transition] = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
        self.max_priority = 1.0
        self.n_step_buffer: Deque[Transition] = deque(maxlen=n_step)

    def _get_n_step_transition(self) -> Transition:
        reward, next_state, done = 0.0, self.n_step_buffer[-1][3], self.n_step_buffer[-1][4]
        for idx, (_, _, r, ns, d) in enumerate(self.n_step_buffer):
            reward += (self.gamma ** idx) * float(r)
            next_state = ns
            if d:
                done = True
                break
        state, action = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
        return state, action, reward, next_state, done

    def _add(self, transition: Transition) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.n_step_buffer.append((state, action, reward, next_state, done))
        if len(self.n_step_buffer) >= self.n_step:
            self._add(self._get_n_step_transition())
            self.n_step_buffer.popleft()

        # If episode ends, flush remaining shorter n-step transitions.
        if done:
            while len(self.n_step_buffer) > 0:
                self._add(self._get_n_step_transition())
                self.n_step_buffer.popleft()

    def sample(self, batch_size: int, device: torch.device):
        if len(self.buffer) == 0:
            raise ValueError("Cannot sample from an empty prioritized replay buffer.")

        priorities = self.priorities[:len(self.buffer)]
        probs = priorities ** self.alpha
        probs = probs / probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)

        # Importance-sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()

        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(indices, dtype=torch.long, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def update_priorities(self, indices, td_errors) -> None:
        indices_np = indices.detach().cpu().numpy()
        errors_np = td_errors.detach().abs().cpu().numpy().reshape(-1)
        for idx, err in zip(indices_np, errors_np):
            priority = float(err + self.eps)
            self.priorities[int(idx)] = priority
            self.max_priority = max(self.max_priority, priority)

    def __len__(self) -> int:
        return len(self.buffer)
