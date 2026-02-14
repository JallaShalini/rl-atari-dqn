import gymnasium as gym
import ale_py  # REQUIRED for ALE registration on Windows
import numpy as np


class AtariEnvWrapper:
    def __init__(self, env_id: str, render_mode=None):
        # 🔑 Universal Pong normalization (FINAL, FUTURE-PROOF)
        if "Pong" in env_id:
            env_id = "ALE/Pong-v5"

        self.env = gym.make(env_id, render_mode=render_mode, frameskip=1)

        self.frame_skip = 4

        self.obs_buffer = np.zeros(
            (2,) + self.env.observation_space.shape,
            dtype=np.uint8
        )

    def reset(self):
        obs, _ = self.env.reset()
        self.obs_buffer[0] = obs
        self.obs_buffer[1] = obs
        return obs

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False

        for i in range(self.frame_skip):
            obs, reward, done, truncated, _ = self.env.step(action)
            total_reward += reward

            if i == self.frame_skip - 2:
                self.obs_buffer[0] = obs
            elif i == self.frame_skip - 1:
                self.obs_buffer[1] = obs

            if done or truncated:
                break

        max_frame = np.maximum(self.obs_buffer[0], self.obs_buffer[1])
        return max_frame, total_reward, done, truncated

    @property
    def action_space(self):
        return self.env.action_space

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
