import os
import sys
import argparse
import imageio
import numpy as np

# ---- Fix Python path (critical for CLI + Docker) ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.environment.atari_env_wrapper import AtariEnvWrapper
from src.environment.preprocessing import FrameStack
from src.agent.dqn_agent import DQNAgent
from src.utils.checkpoint import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Record DQN gameplay video")
    parser.add_argument("--game", type=str, default="ALE/Pong-v5")
    parser.add_argument("--model", type=str, default="models/latest_model.pth")
    parser.add_argument("--output", type=str, default="gameplay_videos/demo.mp4")
    parser.add_argument("--episodes", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Environment with RGB frames for video (headless)
    env = AtariEnvWrapper(args.game, render_mode="rgb_array")
    stacker = FrameStack()

    num_actions = env.action_space.n

    # Agent (greedy only)
    agent = DQNAgent(num_actions=num_actions)
    load_checkpoint(agent.q_network, path=args.model)
    agent.q_network.eval()

    frames = []

    for _ in range(args.episodes):
        obs = env.reset()
        state = stacker.reset(obs)

        done = False

        while not done:
            # Capture frame BEFORE action
            frame = env.render()
            if frame is not None:
                frames.append(frame)

            action = agent.select_action(state, training=False)
            next_obs, reward, done, truncated = env.step(action)
            state = stacker.step(next_obs)

    env.close()

    # Save video
    imageio.mimsave(args.output, frames, fps=30)

    print(f"Saved gameplay video to {args.output}")


if __name__ == "__main__":
    main()
