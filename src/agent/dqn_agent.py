import torch
import torch.nn.functional as F
import numpy as np

from src.agent.q_network import DQN
from src.agent.epsilon_scheduler import EpsilonScheduler
from src.replay_buffer.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        num_actions: int,
        device: str = "cpu",
        gamma: float = 0.99,
        lr: float = 1e-4,
        buffer_capacity: int = 100_000,
        batch_size: int = 32,
        target_update_freq: int = 10_000
    ):
        self.device = device
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Networks
        self.q_network = DQN(input_channels=4, num_actions=num_actions).to(device)
        self.target_network = DQN(input_channels=4, num_actions=num_actions).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # Epsilon scheduler
        self.epsilon_scheduler = EpsilonScheduler()

        # Step counter
        self.total_steps = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Epsilon-greedy action selection.
        """
        epsilon = self.epsilon_scheduler.get_epsilon(self.total_steps)

        if training and np.random.rand() < epsilon:
            return np.random.randint(self.num_actions)

        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        self.q_network.train()

        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(self, state, action, reward, next_state, done):
        """
        Store transition with reward clipping.
        """
        reward = np.clip(reward, -1.0, 1.0)
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        Perform one training step using experience replay.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.int64).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        # Current Q-values
        q_values = self.q_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q_values = torch.max(next_q_values, dim=1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q_values

        # Huber loss
        loss = F.smooth_l1_loss(q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Update target network
        if self.total_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.total_steps += 1

        return loss.item()
