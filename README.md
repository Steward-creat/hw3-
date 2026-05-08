# HW3: DQN and its variants

This project implements HW3 with a 4x4 Gridworld environment and three DQN variants.

## Files

```text
env.py              Gridworld environment: static / player / random
replay_buffer.py    Experience Replay Buffer
models.py           DQN and DuelingDQN networks
agents.py           Naive DQN, Double DQN, Dueling DQN agents
train.py            Main training script
evaluate.py         Evaluation script
train_lightning.py  PyTorch Lightning-style random mode training
plot_utils.py       Reward/loss/success/policy plotting
```

## Install

```bash
pip install torch numpy matplotlib pytorch-lightning
```

## HW3-1: Naive DQN for static mode

```bash
python train.py --mode static --agent naive --episodes 500
```

Outputs:

```text
results/static_naive_reward.png
results/static_naive_loss.png
results/static_naive_success_rate.png
results/static_naive_policy.png
checkpoints/static_naive.pt
```

## HW3-2: Double DQN and Dueling DQN for player mode

Run all methods for comparison:

```bash
python train.py --mode player --agent all --episodes 500
```

Or run individually:

```bash
python train.py --mode player --agent naive --episodes 500
python train.py --mode player --agent double --episodes 500
python train.py --mode player --agent dueling --episodes 500
```

Outputs:

```text
results/player_compare_reward.png
results/player_compare_success_rate.png
results/player_compare_loss.png
results/player_naive_policy.png
results/player_double_policy.png
results/player_dueling_policy.png
```

## HW3-3: Random mode with training tips

PyTorch Lightning-style version with gradient clipping, LR scheduler, epsilon decay, target network update, Huber loss, and optional reward clipping.

```bash
python train_lightning.py --mode random --episodes 500 --grad_clip 1.0 --reward_clip
```

Outputs:

```text
results/random_lightning_reward.png
results/random_lightning_loss.png
results/random_lightning_success_rate.png
results/random_lightning_epsilon.png
results/random_lightning_lr.png
results/random_lightning_policy.png
checkpoints/random_lightning.pt
```

## Evaluate

```bash
python evaluate.py --mode static --agent naive --checkpoint checkpoints/static_naive.pt
python evaluate.py --mode player --agent double --checkpoint checkpoints/player_double.pt
```

Evaluation uses epsilon = 0, so actions are greedy.

## Notes for report

- Naive DQN uses replay buffer and target network.
- Double DQN uses online network to select the next action and target network to evaluate that action.
- Dueling DQN separates state value V(s) and action advantage A(s,a).
- Random mode is harder because object locations change every episode, so training variance is higher.
