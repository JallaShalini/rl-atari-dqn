import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import argparse
import numpy as np
from collections import deque

import gymnasium as gym

from src.environment.atari_env_wrapper import AtariEnvWrapper
from src.environment.preprocessing import FrameStack
from src.agent.dqn_agent import DQNAgent
from src.utils.logger import TrainingLogger
from src.utils.checkpoint import save_checkpoint, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN on Atari")
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--episodes", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()

    # Environment
    env = AtariEnvWrapper(args.game)
    stacker = FrameStack()

    num_actions = env.action_space.n

    # Agent
    agent = DQNAgent(num_actions=num_actions)

    # Logger
    logger = TrainingLogger()

    # Resume training if checkpoint exists
    start_step = load_checkpoint(
        agent.q_network,
        agent.optimizer,
        path="models/latest_model.pth"
    )
    agent.total_steps = start_step

    best_avg_reward = -float("inf")
    reward_window = deque(maxlen=100)

    global_step = agent.total_steps

    for episode in range(args.episodes):
        obs = env.reset()
        state = stacker.reset(obs)

        episode_reward = 0.0
        episode_length = 0
        q_values_sum = 0.0
        q_count = 0

        done = False

        while not done:
            action = agent.select_action(state, training=True)

            next_obs, reward, done, truncated = env.step(action)
            next_state = stacker.step(next_obs)

            agent.store_transition(state, action, reward, next_state, done)

            loss = agent.train_step()
            if loss is not None:
                logger.log_loss(loss, global_step)

            state = next_state
            episode_reward += reward
            episode_length += 1
            global_step += 1

            # Track Q-values
            q_values_sum += 1.0
            q_count += 1

        reward_window.append(episode_reward)
        avg_reward = np.mean(reward_window)

        epsilon = agent.epsilon_scheduler.get_epsilon(agent.total_steps)

        logger.log_episode(
            episode=episode,
            episode_reward=episode_reward,
            episode_length=episode_length,
            avg_q_value=q_values_sum / max(q_count, 1),
            epsilon=epsilon
        )

        # Save latest checkpoint
        save_checkpoint(
            agent.q_network,
            agent.optimizer,
            step=agent.total_steps,
            path="models/latest_model.pth"
        )

        # Save best model
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            save_checkpoint(
                agent.q_network,
                agent.optimizer,
                step=agent.total_steps,
                path="models/best_model.pth"
            )

        print(
            f"Episode {episode} | "
            f"Reward: {episode_reward:.2f} | "
            f"Avg(100): {avg_reward:.2f} | "
            f"Epsilon: {epsilon:.4f}"
        )

        # Early stopping (Pong solved threshold)
        if avg_reward >= 18.0:
            print("Environment solved. Early stopping.")
            break

    env.close()
    logger.close()


if __name__ == "__main__":
    main()
