class EpsilonScheduler:
    def __init__(
        self,
        eps_start: float = 1.0,
        eps_end: float = 0.1,
        decay_steps: int = 1_000_000
    ):
        """
        Linear epsilon decay scheduler.

        ε(step) = max(eps_end,
                      eps_start - step * (eps_start - eps_end) / decay_steps)
        """
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.decay_steps = decay_steps

    def get_epsilon(self, step: int) -> float:
        """
        Return epsilon value for a given global step.
        """
        epsilon = self.eps_start - (
            step * (self.eps_start - self.eps_end) / self.decay_steps
        )
        return max(self.eps_end, epsilon)
