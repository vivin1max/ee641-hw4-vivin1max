import numpy as np
from typing import Tuple
from environment import GridWorldEnv


class QIteration:
    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size * env.grid_size
        self.n_actions = env.action_space
        self.q_values = np.zeros((self.n_states, self.n_actions))
        self.history = []

    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int]:
        q_values = self.q_values.copy()
        
        for it in range(1, max_iterations + 1):
            new_q = np.zeros_like(q_values)
            
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    new_q[s, a] = self.bellman_update(s, a, q_values)
            
            delta = np.max(np.abs(new_q - q_values))
            self.history.append(delta)
            q_values = new_q
            
            if delta < self.epsilon:
                self.q_values = q_values
                return q_values, it
        
        self.q_values = q_values
        return q_values, max_iterations

    def bellman_update(self, state: int, action: int, q_values: np.ndarray) -> float:
        transitions = self.env.get_transition_prob(state, action)
        
        q_val = 0.0
        for next_state, prob in transitions.items():
            reward = self.env.get_reward(state, action, next_state)
            
            if self.env.is_terminal(next_state):
                next_val = 0.0
            else:
                next_val = np.max(q_values[next_state])
            
            q_val += prob * (reward + self.gamma * next_val)
        
        return float(q_val)

    def extract_policy(self, q_values: np.ndarray) -> np.ndarray:
        policy = np.zeros(self.n_states, dtype=int)
        
        for s in range(self.n_states):
            policy[s] = int(np.argmax(q_values[s]))
        
        return policy

    def extract_values(self, q_values: np.ndarray) -> np.ndarray:
        return np.max(q_values, axis=1)

    def compute_bellman_error(self, q_values: np.ndarray) -> float:
        max_error = 0.0
        
        for s in range(self.n_states):
            for a in range(self.n_actions):
                target = self.bellman_update(s, a, q_values)
                error_sa = abs(q_values[s, a] - target)
                max_error = max(max_error, error_sa)
        
        return float(max_error)