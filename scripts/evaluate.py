import os
import sys
import argparse
import numpy as np

# ---- Fix Python path (critical for CLI + Docker) ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.environment.atari_env_wrapper import AtariEnvWrapper
from src.environment.preprocessing import FrameStack
from src.agent.dqn_agent import DQNAgent
from src.utils.checkpoint import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DQN Agent")
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--model", type=str, default="models/latest_model.pth")
    return parser.parse_args()


def main():
    args = parse_args()

    # Environment
    env = AtariEnvWrapper(args.game)
    stacker = FrameStack()

    num_actions = env.action_space.n

    # Agent (no exploration)
    agent = DQNAgent(num_actions=num_actions)
    load_checkpoint(agent.q_network, path=args.model)
    agent.q_network.eval()

    total_rewards = []

    for _ in range(100):
        obs = env.reset()
        state = stacker.reset(obs)

        episode_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, training=False)
            next_obs, reward, done, truncated = env.step(action)
            state = stacker.step(next_obs)
            episode_reward += reward

        total_rewards.append(episode_reward)

    env.close()

    avg_reward = float(np.mean(total_rewards))

    # ---- CRITICAL: single-line parsable output ----
    print(f"Average Reward: {avg_reward:.2f}")


if __name__ == "__main__":
    main()
