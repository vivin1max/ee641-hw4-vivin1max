import numpy as np
from typing import Tuple, List, Optional, Dict


class GridWorldEnv:
    """
    5x5 Stochastic GridWorld Environment.

    The agent navigates a grid with stochastic transitions:
    - 0.8 probability of moving in the intended direction
    - 0.1 probability of drifting left (perpendicular)
    - 0.1 probability of drifting right (perpendicular)

    Grid layout:
    - Start: (0, 0)
    - Goal: (4, 4)
    - Obstacles: (2, 2), (1, 3)
    - Penalties: (3, 1), (0, 3)
    """

    def __init__(self, seed: Optional[int] = None):
  
        self.grid_size = 5
        self.max_steps = 50

        # Define special cells
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

        # Rewards
        self.goal_reward = 10.0
        self.penalty_reward = -5.0
        self.step_cost = -0.1

        # Transition probabilities
        self.prob_intended = 0.8
        self.prob_drift = 0.1

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = 4
        self.action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']

        if seed is not None:
            np.random.seed(seed)

        self.reset()

    def reset(self) -> int:
        self.agent_pos = self.start_pos
        self.steps = 0
        self.done = False
        return self._pos_to_state(self.agent_pos)

    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        if self.done:
            return self._pos_to_state(self.agent_pos), 0.0, True, {}

        # Get next position based on stochastic transitions
        next_positions = self._get_next_positions(self.agent_pos, action)
        
        # Sample next position
        probs = [p for _, p in next_positions]
        indices = np.arange(len(next_positions))
        chosen_idx = np.random.choice(indices, p=probs)
        next_pos = next_positions[chosen_idx][0]

        # Calculate reward
        reward = self._calculate_reward(next_pos)

        # Update state
        self.agent_pos = next_pos
        self.steps += 1

        # Check termination
        if self.agent_pos == self.goal_pos:
            self.done = True
        elif self.steps >= self.max_steps:
            self.done = True

        return self._pos_to_state(self.agent_pos), reward, self.done, {}

    def get_transition_prob(self, state: int, action: int) -> Dict[int, float]:
        pos = self._state_to_pos(state)
        
        # If terminal state (goal), stay there with prob 1
        if pos == self.goal_pos:
            return {state: 1.0}

        next_positions = self._get_next_positions(pos, action)
        
        transitions = {}
        for next_pos, prob in next_positions:
            next_state = self._pos_to_state(next_pos)
            transitions[next_state] = transitions.get(next_state, 0.0) + prob
            
        return transitions

    def get_reward(self, state: int, action: int, next_state: int) -> float:
        # Reward depends on entering the next state
        next_pos = self._state_to_pos(next_state)
        return self._calculate_reward(next_pos)

    def is_terminal(self, state: int) -> bool:
        pos = self._state_to_pos(state)
        return pos == self.goal_pos

    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        return pos[0] * self.grid_size + pos[1]

    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        return (state // self.grid_size, state % self.grid_size)

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        if not (0 <= r < self.grid_size and 0 <= c < self.grid_size):
            return False
        if pos in self.obstacles:
            return False
        return True

    def _get_next_positions(self, pos: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float]]:
        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        # Deltas: (-1, 0), (0, 1), (1, 0), (0, -1)
        deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]
        
        # Intended direction
        intended_delta = deltas[action]
        
        # Perpendicular directions (left and right relative to action)
        # If UP (0), Left is LEFT (3), Right is RIGHT (1)
        # If RIGHT (1), Left is UP (0), Right is DOWN (2)
        # If DOWN (2), Left is RIGHT (1), Right is LEFT (3)
        # If LEFT (3), Left is DOWN (2), Right is UP (0)
        left_drift_idx = (action - 1) % 4
        right_drift_idx = (action + 1) % 4
        
        left_drift_delta = deltas[left_drift_idx]
        right_drift_delta = deltas[right_drift_idx]
        
        outcomes = [
            (intended_delta, self.prob_intended),
            (left_drift_delta, self.prob_drift),
            (right_drift_delta, self.prob_drift)
        ]
        
        results = []
        for delta, prob in outcomes:
            next_r = pos[0] + delta[0]
            next_c = pos[1] + delta[1]
            next_pos = (next_r, next_c)
            
            if self._is_valid_pos(next_pos):
                results.append((next_pos, prob))
            else:
                # If invalid (wall or obstacle), stay in place
                results.append((pos, prob))
                
        return results

    def _calculate_reward(self, pos: Tuple[int, int]) -> float:
        if pos == self.goal_pos:
            return self.goal_reward
        elif pos in self.penalties:
            return self.penalty_reward
        else:
            return self.step_cost

    def render(self, value_function: Optional[np.ndarray] = None) -> None:
        grid = np.full((self.grid_size, self.grid_size), ' . ')
        
        # Mark special cells
        grid[self.start_pos] = ' S '
        grid[self.goal_pos] = ' G '
        for obs in self.obstacles:
            grid[obs] = '###'
        for pen in self.penalties:
            grid[pen] = ' P '
            
        # Mark agent
        if hasattr(self, 'agent_pos'):
            grid[self.agent_pos] = ' A '
            
        print("-" * 20)
        for r in range(self.grid_size):
            line = ""
            for c in range(self.grid_size):
                line += grid[r, c]
            print(line)
        print("-" * 20)