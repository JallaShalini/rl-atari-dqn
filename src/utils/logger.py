from torch.utils.tensorboard import SummaryWriter
import os


class TrainingLogger:
    def __init__(self, log_dir: str = "logs/tensorboard"):
        """
        TensorBoard logger for training metrics.
        """
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)

    def log_episode(
        self,
        episode: int,
        episode_reward: float,
        episode_length: int,
        avg_q_value: float,
        epsilon: float
    ):
        """
        Log per-episode metrics.
        """
        self.writer.add_scalar("Episode/Reward", episode_reward, episode)
        self.writer.add_scalar("Episode/Length", episode_length, episode)
        self.writer.add_scalar("Episode/Avg_Q_Value", avg_q_value, episode)
        self.writer.add_scalar("Episode/Epsilon", epsilon, episode)

    def log_loss(self, loss: float, step: int):
        """
        Log training loss per step.
        """
        self.writer.add_scalar("Training/Loss", loss, step)

    def close(self):
        self.writer.close()
