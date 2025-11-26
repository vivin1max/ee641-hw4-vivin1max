"""
Experience replay buffer for multi-agent DQN training.
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from collections import deque, namedtuple

Transition = namedtuple('Transition',
                        ('obs_A', 'obs_B', 
                         'action_A', 'action_B', 
                         'comm_A', 'comm_B',
                         'reward', 
                         'next_obs_A', 'next_obs_B', 
                         'done'))


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.

    Stores joint experiences from both agents for coordinated learning.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store a transition in the buffer.

        Args:
            state_A: Agent A's observation
            state_B: Agent B's observation
            action_A: Agent A's action
            action_B: Agent B's action
            comm_A: Communication from A to B
            comm_B: Communication from B to A
            reward: Shared reward
            next_state_A: Agent A's next observation
            next_state_B: Agent B's next observation
            done: Whether episode terminated
        """
        # Create transition tuple
        transition = Transition(state_A, state_B, action_A, action_B,
                                comm_A, comm_B, reward,
                                next_state_A, next_state_B, done)
        # Add to buffer 
        self.memory.append(transition)

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Batch of transitions as separate arrays for each component
        """
        transitions = random.sample(self.memory, batch_size)

        # Transpose the batch 
        batch = Transition(*zip(*transitions))

        # Convert to appropriate numpy arrays
        obs_A = np.array(batch.obs_A)
        obs_B = np.array(batch.obs_B)
        action_A = np.array(batch.action_A)
        action_B = np.array(batch.action_B)
        comm_A = np.array(batch.comm_A)
        comm_B = np.array(batch.comm_B)
        reward = np.array(batch.reward)
        next_obs_A = np.array(batch.next_obs_A)
        next_obs_B = np.array(batch.next_obs_B)
        done = np.array(batch.done)

        # Return tuple of arrays
        return (obs_A, obs_B, action_A, action_B, comm_A, comm_B,
                reward, next_obs_A, next_obs_B, done)

    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.memory)


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay for importance sampling.

    Samples transitions based on TD-error magnitude.
    """

    def __init__(self, capacity: int = 10000, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 100000,
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_steps: Steps to anneal beta to 1.0
            seed: Random seed
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.frame = 1

        # Initialize data storage using ReplayBuffer
        self.buffer = ReplayBuffer(capacity, seed)
        self.priorities = []
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

    def push(self, *args, **kwargs) -> None:
        """
        Store transition with maximum priority.

        New transitions get maximum priority to ensure they're sampled at least once.
        """
        # Store transition in underlying buffer
        self.buffer.push(*args, **kwargs)
        
        # Assign maximum priority to new transition
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.priorities) < self.capacity:
            self.priorities.append(max_priority)
        else:
            # Overwrite oldest priority (circular buffer behavior)
            idx = (len(self.buffer) - 1) % self.capacity
            if idx < len(self.priorities):
                self.priorities[idx] = max_priority

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample batch with prioritization.

        Returns:
            transitions: Batch of transitions (10 numpy arrays)
            weights: Importance sampling weights
            indices: Indices for updating priorities
        """
        # Update beta based on schedule
        self.beta = min(1.0, self.beta_start + self.frame / self.beta_steps)
        self.frame += 1
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities[:len(self.buffer)])
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample transitions based on priorities
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
        
        # Get transitions from buffer
        sampled_transitions = [self.buffer.memory[i] for i in indices]
        batch = Transition(*zip(*sampled_transitions))
        
        # Convert to numpy arrays (same format as ReplayBuffer.sample)
        obs_A = np.array(batch.obs_A)
        obs_B = np.array(batch.obs_B)
        action_A = np.array(batch.action_A)
        action_B = np.array(batch.action_B)
        comm_A = np.array(batch.comm_A)
        comm_B = np.array(batch.comm_B)
        reward = np.array(batch.reward)
        next_obs_A = np.array(batch.next_obs_A)
        next_obs_B = np.array(batch.next_obs_B)
        done = np.array(batch.done)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** -self.beta
        weights /= weights.max()
        
        # Return transitions, weights, and indices
        transitions = (obs_A, obs_B, action_A, action_B, comm_A, comm_B,
                      reward, next_obs_A, next_obs_B, done)
        
        return transitions, weights, indices

    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions to update
            priorities: New priority values (typically TD-errors)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = max(priority, 1e-6)

    def __len__(self) -> int:
        """Get current size of buffer."""
        return len(self.buffer)