# HW3 Report: DQN and its variants

## 1. Setup and Reference

This homework is based on the *Deep Reinforcement Learning in Action* reference code. In the provided Chapter 8 code, the main DQN-related components include an experience replay class and a Q-network. The original code uses a Mario environment and a convolutional Q-network, while this homework adapts the idea to the required Gridworld setting.

## 2. HW3-1: Naive DQN for static mode

### Method

Naive DQN replaces the Q-table with a neural network. The input is the Gridworld state, and the output is a Q-value for each action: up, down, left, and right.

The replay buffer stores transitions:

```text
(state, action, reward, next_state, done)
```

During training, a mini-batch is sampled randomly from the buffer. This reduces correlation between consecutive samples and improves training stability.

### Target value

For Naive DQN, the target is:

```text
y = r + gamma * max_a Q_target(s', a)
```

If the episode is done, the target becomes:

```text
y = r
```

### Static mode result discussion

Static mode is the easiest setting because the player, goal, pit, and wall positions are fixed. The model can usually learn a stable path after enough episodes. The reward curve should increase as the agent learns to avoid the pit and reach the goal.

## 3. HW3-2: Enhanced DQN variants for player mode

### Double DQN

Naive DQN may overestimate Q-values because the same max operation is used to select and evaluate the next action. Double DQN reduces this problem by separating action selection and action evaluation.

```text
next_action = argmax_a Q_online(s', a)
y = r + gamma * Q_target(s', next_action)
```

The online network chooses the action, while the target network evaluates it. This usually makes learning more stable.

### Dueling DQN

Dueling DQN separates the Q-value into a state value and an action advantage:

```text
Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
```

This helps the network learn which states are valuable even when the difference between actions is small.

### Player mode result discussion

Player mode is harder than static mode because the initial player position changes. Naive DQN can still learn, but Double DQN is expected to be more stable due to reduced overestimation. Dueling DQN may learn faster because it can estimate state values more efficiently.

## 4. HW3-3: Random mode with training tips

Random mode is the hardest setting because all object positions change. The state distribution is more diverse, so training is less stable.

The implemented training techniques are:

1. Gradient clipping: prevents unstable gradient updates.
2. Learning rate scheduling: gradually reduces the learning rate.
3. Epsilon decay: starts with more exploration and gradually shifts to exploitation.
4. Target network update: stabilizes target Q-value calculation.
5. Huber loss: more robust than MSE when Q-targets fluctuate.
6. Optional reward clipping: limits extreme reward changes.

## 5. Conclusion

Naive DQN works well in static mode because the environment is fixed and easy to memorize. In player mode, Double DQN improves stability by reducing Q-value overestimation, while Dueling DQN improves learning efficiency by separating state value and action advantage. In random mode, the environment becomes much harder because the agent must generalize across many object placements. Training tricks such as gradient clipping, learning rate scheduling, epsilon decay, and target network updates help stabilize learning.

Overall, Naive DQN is suitable for simple environments, Double DQN is useful when Q-value overestimation is a problem, and Dueling DQN is helpful when learning state values efficiently is important.
