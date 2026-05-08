from __future__ import annotations
import argparse
import os
import json
from collections import deque
import numpy as np
import torch
from torch import nn
try:
    import pytorch_lightning as pl
except Exception as exc:
    raise SystemExit("Please install PyTorch Lightning: pip install pytorch-lightning") from exc
from env import GridworldEnv
from models import DQN
from replay_buffer import ReplayBuffer
from plot_utils import plot_curve, plot_policy

class LightningDQN(pl.LightningModule):
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.9, hidden_dim=128):
        super().__init__()
        self.save_hyperparameters()
        self.online_net = DQN(state_dim, action_dim, hidden_dim)
        self.target_net = DQN(state_dim, action_dim, hidden_dim)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.loss_fn = nn.SmoothL1Loss()

    def forward(self, x):
        return self.online_net(x)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.online_net.parameters(), lr=self.hparams.lr)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=150, gamma=0.7)
        return {"optimizer": opt, "lr_scheduler": sch}

    def training_step(self, batch, batch_idx):
        states, actions, rewards, next_states, dones = batch
        q_pred = self.online_net(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.hparams.gamma * next_q * (1.0 - dones)
        loss = self.loss_fn(q_pred, target)
        self.log("train_loss", loss)
        return loss

class OneBatchDataset(torch.utils.data.IterableDataset):
    def __init__(self, replay: ReplayBuffer, batch_size: int, device: str = "cpu"):
        self.replay = replay
        self.batch_size = batch_size
        self.device = torch.device(device)
    def __iter__(self):
        while True:
            yield self.replay.sample(self.batch_size, self.device)

def epsilon_by_episode(ep, start, end, decay):
    return max(end, start * (decay ** ep))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["random", "static", "player"], default="random")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=10000)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_end", type=float, default=0.05)
    p.add_argument("--epsilon_decay", type=float, default=0.995)
    p.add_argument("--target_update_freq", type=int, default=50)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--reward_clip", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    args = p.parse_args()

    pl.seed_everything(args.seed, workers=True)
    env = GridworldEnv(mode=args.mode, max_steps=args.max_steps, seed=args.seed)
    model = LightningDQN(env.state_dim, env.action_dim, lr=args.lr, gamma=args.gamma)
    replay = ReplayBuffer(args.buffer_size, seed=args.seed)
    opt = model.configure_optimizers()["optimizer"]
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=150, gamma=0.7)

    rewards, losses, successes, epsilons, lrs = [], [], [], [], []
    recent_success = deque(maxlen=50)
    train_steps = 0

    for ep in range(args.episodes):
        state = env.reset(); ep_reward = 0.0; ep_losses = []; success = 0
        epsilon = epsilon_by_episode(ep, args.epsilon_start, args.epsilon_end, args.epsilon_decay)
        for _ in range(args.max_steps):
            if np.random.rand() < epsilon:
                action = np.random.randint(env.action_dim)
            else:
                with torch.no_grad():
                    action = int(model(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())
            next_state, reward, done, info = env.step(action)
            if args.reward_clip:
                reward = float(np.clip(reward, -1.0, 1.0))
            replay.push(state, action, reward, next_state, done)
            state = next_state; ep_reward += reward
            if len(replay) >= args.batch_size:
                batch = replay.sample(args.batch_size, torch.device("cpu"))
                loss = model.training_step(batch, 0)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.online_net.parameters(), args.grad_clip)
                opt.step()
                ep_losses.append(float(loss.item()))
                train_steps += 1
                if train_steps % args.target_update_freq == 0:
                    model.target_net.load_state_dict(model.online_net.state_dict())
            if done:
                success = int(info.get("event") == "goal")
                break
        scheduler.step()
        recent_success.append(success)
        rewards.append(ep_reward); losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        successes.append(float(np.mean(recent_success))); epsilons.append(epsilon); lrs.append(opt.param_groups[0]["lr"])
        if (ep + 1) % 50 == 0:
            print(f"[lightning] ep={ep+1:4d} reward={ep_reward:7.2f} loss={losses[-1]:.4f} success50={successes[-1]:.2f} eps={epsilon:.3f} lr={lrs[-1]:.6f}")

    os.makedirs(args.results_dir, exist_ok=True); os.makedirs(args.checkpoint_dir, exist_ok=True)
    hist = {"rewards": rewards, "losses": losses, "success_rate": successes, "epsilon": epsilons, "lr": lrs}
    with open(os.path.join(args.results_dir, "random_lightning_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    torch.save({"online_net": model.online_net.state_dict()}, os.path.join(args.checkpoint_dir, "random_lightning.pt"))
    plot_curve(rewards, "random lightning reward", "Total Reward", os.path.join(args.results_dir, "random_lightning_reward.png"))
    plot_curve(losses, "random lightning loss", "Loss", os.path.join(args.results_dir, "random_lightning_loss.png"))
    plot_curve(successes, "random lightning success", "Success Rate", os.path.join(args.results_dir, "random_lightning_success_rate.png"))
    plot_curve(epsilons, "random lightning epsilon", "Epsilon", os.path.join(args.results_dir, "random_lightning_epsilon.png"))
    plot_curve(lrs, "random lightning lr", "Learning Rate", os.path.join(args.results_dir, "random_lightning_lr.png"))
    class Wrapper:
        def __init__(self, net): self.net = net
        def act(self, state, epsilon=0.0):
            with torch.no_grad(): return int(self.net(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())
    plot_policy(env, Wrapper(model.online_net), os.path.join(args.results_dir, "random_lightning_policy.png"))

if __name__ == "__main__":
    main()
