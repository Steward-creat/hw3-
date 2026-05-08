from __future__ import annotations
import os
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt

ARROWS = ["↑", "↓", "←", "→"]


def moving_average(values: List[float], window: int = 20):
    if len(values) == 0:
        return []
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def plot_curve(values, title: str, ylabel: str, path: str, ma_window: int = 20):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure()
    plt.plot(values, label="raw")
    ma = moving_average(values, ma_window)
    if len(ma) > 0 and len(ma) != len(values):
        plt.plot(range(ma_window - 1, ma_window - 1 + len(ma)), ma, label=f"moving avg {ma_window}")
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_compare(histories: Dict[str, Dict[str, list]], metric: str, title: str, ylabel: str, path: str, ma_window: int = 20):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure()
    for name, hist in histories.items():
        values = hist.get(metric, [])
        ma = moving_average(values, ma_window)
        if len(ma) > 0 and len(ma) != len(values):
            plt.plot(range(ma_window - 1, ma_window - 1 + len(ma)), ma, label=name)
        else:
            plt.plot(values, label=name)
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_policy(env, agent, path: str, epsilon: float = 0.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = env.size
    text = [["" for _ in range(size)] for _ in range(size)]
    fixed_goal, fixed_pit, fixed_wall = env.goal, env.pit, env.wall
    for r in range(size):
        for c in range(size):
            pos = (r, c)
            if pos == fixed_goal:
                text[r][c] = "G"
            elif pos == fixed_pit:
                text[r][c] = "X"
            elif pos == fixed_wall:
                text[r][c] = "W"
            else:
                old_player = env.player
                env.player = pos
                state = env.get_state()
                action = agent.act(state, epsilon)
                env.player = old_player
                text[r][c] = ARROWS[action]
    fig, ax = plt.subplots()
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_xticks(np.arange(0, size + 1))
    ax.set_yticks(np.arange(0, size + 1))
    ax.grid(True)
    ax.invert_yaxis()
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    for r in range(size):
        for c in range(size):
            ax.text(c + 0.5, r + 0.5, text[r][c], ha="center", va="center", fontsize=18)
    ax.set_title("Learned Policy")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
