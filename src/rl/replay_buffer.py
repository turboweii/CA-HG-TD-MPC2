"""Ring-buffer experience replay for SAC."""

import numpy as np


class ReplayBuffer:
    """Fixed-capacity ring buffer of (s, a, r, s2, done) transitions."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int,
                 other_act_dim: int = 0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.obs2 = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.acts = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.other_acts = np.zeros((self.capacity, other_act_dim),
                                   dtype=np.float32)
        self.rews = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s, a, r, s2, done, other_a=None):
        i = self.ptr
        self.obs[i] = s
        self.acts[i] = a
        self.rews[i] = r
        self.obs2[i] = s2
        self.dones[i] = 1.0 if done else 0.0
        if other_a is not None:
            self.other_acts[i] = other_a
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.obs[idx], self.acts[idx], self.rews[idx],
            self.obs2[idx], self.dones[idx],
            self.other_acts[idx],
        )

    def __len__(self):
        return self.size
