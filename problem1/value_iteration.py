import numpy as np
from typing import Tuple
from environment import GridWorldEnv


class ValueIteration:
    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size * env.grid_size
        self.n_actions = env.action_space
        self.values = np.zeros(self.n_states)
        self.history = []

    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int]:
        values = self.values.copy()
        
        for it in range(1, max_iterations + 1):
            new_values = np.zeros_like(values)
            
            for s in range(self.n_states):
                new_values[s] = self.bellman_backup(s, values)
            
            delta = np.max(np.abs(new_values - values))
            self.history.append(delta)
            values = new_values
            
            if delta < self.epsilon:
                self.values = values
                return values, it
        
        self.values = values
        return values, max_iterations

    def compute_q_values(self, state: int, values: np.ndarray) -> np.ndarray:
        if self.env.is_terminal(state):
            return np.zeros(self.n_actions)
        
        q_values = np.zeros(self.n_actions)
        
        for a in range(self.n_actions):
            transitions = self.env.get_transition_prob(state, a)
            q = 0.0
            for next_state, prob in transitions.items():
                r = self.env.get_reward(state, a, next_state)
                q += prob * (r + self.gamma * values[next_state])
            q_values[a] = q
        
        return q_values

    def extract_policy(self, values: np.ndarray) -> np.ndarray:
        policy = np.zeros(self.n_states, dtype=int)
        
        for s in range(self.n_states):
            if self.env.is_terminal(s):
                policy[s] = 0
            else:
                q_values = self.compute_q_values(s, values)
                policy[s] = int(np.argmax(q_values))
        
        return policy

    def bellman_backup(self, state: int, values: np.ndarray) -> float:
        if self.env.is_terminal(state):
            return 0.0
        
        q_values = self.compute_q_values(state, values)
        return float(np.max(q_values))

    def compute_bellman_error(self, values: np.ndarray) -> float:
        max_error = 0.0
        
        for s in range(self.n_states):
            target = self.bellman_backup(s, values)
            error_s = abs(values[s] - target)
            max_error = max(max_error, error_s)
        
        return float(max_error)