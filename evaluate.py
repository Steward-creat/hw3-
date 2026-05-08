from __future__ import annotations
import argparse
import torch
import numpy as np
from env import GridworldEnv
from agents import DQNConfig, NaiveDQNAgent, DoubleDQNAgent, DuelingDQNAgent
from plot_utils import plot_policy

AGENTS = {"naive": NaiveDQNAgent, "double": DoubleDQNAgent, "dueling": DuelingDQNAgent}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["static", "player", "random"], default="static")
    p.add_argument("--agent", choices=["naive", "double", "dueling"], default="naive")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    env = GridworldEnv(size=args.size, mode=args.mode, max_steps=args.max_steps, seed=args.seed)
    cfg = DQNConfig()
    agent = AGENTS[args.agent](env.state_dim, env.action_dim, cfg, device="cpu", seed=args.seed)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    agent.online_net.load_state_dict(ckpt["online_net"])
    rewards, successes, steps = [], [], []
    for _ in range(args.episodes):
        state = env.reset(); total = 0.0; success = 0
        for _ in range(args.max_steps):
            action = agent.act(state, epsilon=0.0)
            state, reward, done, info = env.step(action)
            total += reward
            if done:
                success = int(info.get("event") == "goal")
                break
        rewards.append(total); successes.append(success); steps.append(info.get("steps", args.max_steps))
    print(f"Average reward: {np.mean(rewards):.2f}")
    print(f"Success rate:   {np.mean(successes):.2f}")
    print(f"Average steps:  {np.mean(steps):.2f}")
    plot_policy(env, agent, f"{args.results_dir}/{args.mode}_{args.agent}_eval_policy.png")

if __name__ == "__main__":
    main()
