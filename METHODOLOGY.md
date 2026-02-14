# 🧠 Methodology: Atari Deep Q-Network with MLOps Pipeline

This document describes the theoretical foundation, system design, training strategy, and experimental analysis of the Deep Q-Network (DQN) agent developed for Atari game environments. The goal is to demonstrate a complete understanding of reinforcement learning principles as well as production-grade engineering practices.

## 1. Deep Q-Network (DQN) Theory

Reinforcement Learning (RL) models the interaction between an agent and an environment as a Markov Decision Process (MDP). At each time step, the agent observes a state \( s_t \), takes an action \( a_t \), receives a reward \( r_t \), and transitions to a new state \( s_{t+1} \).

Q-learning estimates the optimal action-value function:

Q(s, a) = E[ Σ γ^t r_t ]

Deep Q-Networks (DQN) approximate this Q-function using a deep neural network, enabling learning directly from high-dimensional inputs such as raw image frames.

This project implements DQN **from scratch**, without using high-level RL libraries, following the original DeepMind approach.

## 2. CNN Architecture

The Q-network uses a convolutional neural network identical to the architecture proposed in the original DQN paper.

Input shape:
(4, 84, 84) — four stacked grayscale frames

Architecture:
- Conv1: 32 filters, 8×8 kernel, stride 4
- Conv2: 64 filters, 4×4 kernel, stride 2
- Conv3: 64 filters, 3×3 kernel, stride 1
- Fully Connected: 512 units
- Output layer: One Q-value per discrete action

ReLU activation is used after every convolutional and fully connected layer.

This architecture effectively captures spatial and temporal features from Atari frames.

## 3. Hyperparameters

| Parameter                | Value        |
|--------------------------|--------------|
| Discount factor (γ)      | 0.99         |
| Learning rate            | 1e-4         |
| Replay buffer size       | 100,000      |
| Batch size               | 32           |
| Target update frequency  | 10,000 steps |
| Initial epsilon          | 1.0          |
| Minimum epsilon          | 0.1          |
| Epsilon decay steps      | 1,000,000    |
| Optimizer                | Adam         |
| Loss function            | Huber Loss   |

## 4. Exploration Strategy

An epsilon-greedy exploration strategy is used.

- The agent selects a random action with probability ε
- Otherwise, it selects the action with the highest predicted Q-value

Epsilon decays linearly from 1.0 to 0.1 over 1,000,000 environment steps. During evaluation, epsilon is set to 0.0 to ensure fully greedy behavior.

## 5. Training Stability Techniques

Several techniques were implemented to stabilize training:

- Experience Replay: Random sampling from a replay buffer breaks temporal correlations.
- Target Network: A separate target Q-network reduces oscillations and divergence.
- Reward Clipping: Rewards are clipped to the range [-1, 1].
- Huber Loss: Reduces sensitivity to outliers compared to MSE.
- Frame Skipping and Max Pooling: Improves learning efficiency and robustness.

These techniques collectively ensure stable and reproducible training.

## 6. Training Curves

Training curves show a steady improvement in average episode reward over time, indicating successful policy learning. Loss values stabilize as the agent converges.

(Training plots are included in the analysis notebook.)

## 7. Failure Analysis

Early training exhibited unstable performance due to sparse rewards and high exploration. This was mitigated by:

- Increasing replay buffer size
- Using Huber loss instead of MSE
- Slower epsilon decay

Occasional performance drops were observed due to policy overfitting, which was addressed through target network updates and early stopping criteria.

## 8. MLOps and Reproducibility

The project is fully containerized using Docker with separate images for training and inference.

- Training image includes all dependencies for learning and evaluation
- Inference image is lightweight and optimized for deployment
- Experiment tracking is performed using TensorBoard
- Model checkpoints are saved and restored for reproducibility

The entire pipeline is automated via submission.yml.


