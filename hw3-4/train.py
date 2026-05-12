from __future__ import annotations
import argparse
import os
import json
from collections import deque
import numpy as np
import torch
from env import GridworldEnv
from agents import DQNConfig, NaiveDQNAgent, DoubleDQNAgent, DuelingDQNAgent, RainbowDQNAgent
from plot_utils import plot_curve, plot_compare, plot_policy

AGENTS = {
    "naive": NaiveDQNAgent,
    "double": DoubleDQNAgent,
    "dueling": DuelingDQNAgent,
    "rainbow": RainbowDQNAgent,
}


def epsilon_by_episode(ep: int, start: float, end: float, decay: float) -> float:
    return max(end, start * (decay ** ep))


def train_one(args, agent_name: str):
    env = GridworldEnv(size=args.size, mode=args.mode, max_steps=args.max_steps, seed=args.seed)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    cfg = DQNConfig(
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        target_update_freq=args.target_update_freq,
        hidden_dim=args.hidden_dim,
        loss=args.loss,
        grad_clip=args.grad_clip,
        n_step=args.n_step,
        per_alpha=args.per_alpha,
        per_beta=args.per_beta,
        per_beta_increment=args.per_beta_increment,
    )
    agent = AGENTS[agent_name](env.state_dim, env.action_dim, cfg, device=device, seed=args.seed)
    if args.lr_scheduler:
        agent.set_scheduler(torch.optim.lr_scheduler.StepLR(agent.optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma))

    rewards, losses, successes, epsilons, lrs, steps_list = [], [], [], [], [], []
    recent_success = deque(maxlen=50)

    for ep in range(args.episodes):
        state = env.reset()
        ep_reward = 0.0
        ep_losses = []
        epsilon = epsilon_by_episode(ep, args.epsilon_start, args.epsilon_end, args.epsilon_decay)
        success = 0
        info = {"steps": args.max_steps}
        for _ in range(args.max_steps):
            action = agent.act(state, epsilon)
            next_state, reward, done, info = env.step(action)
            if args.reward_clip:
                reward = float(np.clip(reward, -1.0, 1.0))
            agent.store(state, action, reward, next_state, done)
            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)
            state = next_state
            ep_reward += reward
            if done:
                success = int(info.get("event") == "goal")
                break
        if agent.scheduler is not None:
            agent.scheduler.step()
        recent_success.append(success)
        rewards.append(ep_reward)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        successes.append(float(np.mean(recent_success)))
        epsilons.append(epsilon)
        lrs.append(agent.optimizer.param_groups[0]["lr"])
        steps_list.append(info.get("steps", args.max_steps))
        if (ep + 1) % args.log_interval == 0:
            print(f"[{agent_name}] ep={ep+1:4d} reward={ep_reward:7.2f} loss={losses[-1]:.4f} success50={successes[-1]:.2f} eps={epsilon:.3f}")

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    prefix = f"{args.mode}_{agent_name}"
    hist = {"rewards": rewards, "losses": losses, "success_rate": successes, "epsilon": epsilons, "lr": lrs, "steps": steps_list}
    with open(os.path.join(args.results_dir, f"{prefix}_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    agent.save(os.path.join(args.checkpoint_dir, f"{prefix}.pt"))
    plot_curve(rewards, f"{prefix} reward", "Total Reward", os.path.join(args.results_dir, f"{prefix}_reward.png"))
    plot_curve(losses, f"{prefix} loss", "Loss", os.path.join(args.results_dir, f"{prefix}_loss.png"))
    plot_curve(successes, f"{prefix} success rate", "Success Rate (last 50)", os.path.join(args.results_dir, f"{prefix}_success_rate.png"))
    plot_curve(epsilons, f"{prefix} epsilon", "Epsilon", os.path.join(args.results_dir, f"{prefix}_epsilon.png"))
    plot_curve(lrs, f"{prefix} learning rate", "Learning Rate", os.path.join(args.results_dir, f"{prefix}_lr.png"))
    plot_policy(env, agent, os.path.join(args.results_dir, f"{prefix}_policy.png"))
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["static", "player", "random"], default="static")
    p.add_argument("--agent", choices=["naive", "double", "dueling", "rainbow", "all"], default="naive")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=10000)
    p.add_argument("--target_update_freq", type=int, default=50)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_end", type=float, default=0.05)
    p.add_argument("--epsilon_decay", type=float, default=0.995)
    p.add_argument("--loss", choices=["huber", "mse"], default="huber")
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--lr_scheduler", action="store_true")
    p.add_argument("--lr_step_size", type=int, default=150)
    p.add_argument("--lr_gamma", type=float, default=0.7)
    p.add_argument("--reward_clip", action="store_true")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--checkpoint_dir", default="checkpoints")

    # Rainbow-lite hyperparameters
    p.add_argument("--n_step", type=int, default=3)
    p.add_argument("--per_alpha", type=float, default=0.6)
    p.add_argument("--per_beta", type=float, default=0.4)
    p.add_argument("--per_beta_increment", type=float, default=1e-4)

    args = p.parse_args()

    # Keep HW3-2 behavior unchanged: all = naive, double, dueling.
    names = ["naive", "double", "dueling"] if args.agent == "all" else [args.agent]
    histories = {name: train_one(args, name) for name in names}
    if len(histories) > 1:
        prefix = f"{args.mode}_compare"
        plot_compare(histories, "rewards", f"{args.mode} reward comparison", "Total Reward", os.path.join(args.results_dir, f"{prefix}_reward.png"))
        plot_compare(histories, "success_rate", f"{args.mode} success comparison", "Success Rate", os.path.join(args.results_dir, f"{prefix}_success_rate.png"))
        plot_compare(histories, "losses", f"{args.mode} loss comparison", "Loss", os.path.join(args.results_dir, f"{prefix}_loss.png"))

if __name__ == "__main__":
    main()
