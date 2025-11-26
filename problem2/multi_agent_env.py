"""
Multi-agent gridworld environment with partial observations and communication.
"""

import numpy as np
from typing import Tuple, Optional, List


class MultiAgentEnv:
    """
    Two-agent cooperative gridworld with partial observations.

    Agents must coordinate to simultaneously reach a target cell.
    Each agent observes a 3x3 local patch and exchanges communication signals.
    """

    def __init__(self, grid_size: Tuple[int, int] = (10, 10), obs_window: int = 3,
                 max_steps: int = 50, seed: Optional[int] = None):
        """
        Initialize multi-agent environment.

        Args:
            grid_size: Tuple defining grid dimensions (default 10x10)
            obs_window: Size of local observation window (must be odd, default 3)
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.grid_size = grid_size
        self.obs_window = obs_window
        self.max_steps = max_steps

        if seed is not None:
            np.random.seed(seed)

        # Initialize grid components
        self._initialize_grid()

        # Agent state
        self.agent_positions = [None, None]
        self.comm_signals = [0.0, 0.0]
        self.step_count = 0

    def _initialize_grid(self) -> None:
        """
        Create grid with obstacles and target.

        Grid values:
        - 0: Free cell
        - 1: Obstacle
        - 2: Target
        """
        self.grid = np.zeros(self.grid_size, dtype=int)
        
        # Place target
        while True:
            target_r = np.random.randint(0, self.grid_size[0])
            target_c = np.random.randint(0, self.grid_size[1])
            if self.grid[target_r, target_c] == 0:
                self.grid[target_r, target_c] = 2
                self.target_pos = (target_r, target_c)
                break
                
        # Place obstacles (up to 6)
        num_obstacles = np.random.randint(3, 7)
        count = 0
        while count < num_obstacles:
            r = np.random.randint(0, self.grid_size[0])
            c = np.random.randint(0, self.grid_size[1])
            
            # Avoid corners (start positions usually near corners, but here random)
            if self.grid[r, c] == 0:
                self.grid[r, c] = 1
                count += 1

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset environment to initial state.

        Returns:
            obs_A: Observation for Agent A (11-dimensional vector)
            obs_B: Observation for Agent B (11-dimensional vector)

        Observation format:
        - Elements 0-8: Flattened 3x3 grid patch (row-major order)
        - Element 9: Communication signal from other agent
        - Element 10: Normalized L2 distance between agents
        """
        self.step_count = 0
        self.comm_signals = [0.0, 0.0]
        
        # Place agents
        free_cells = self._find_free_cells()
        # Remove target from free cells for start position
        
        valid_starts = [pos for pos in free_cells if self.grid[pos] != 2]
        
        indices = np.random.choice(len(valid_starts), 2, replace=False)
        self.agent_positions = [valid_starts[indices[0]], valid_starts[indices[1]]]
        
        return self._get_observation(0), self._get_observation(1)

    def step(self, action_A: int, action_B: int, comm_A: float, comm_B: float) -> \
            Tuple[Tuple[np.ndarray, np.ndarray], float, bool]:
        """
        Execute one environment step.

        Args:
            action_A: Agent A's movement action (0:Up, 1:Down, 2:Left, 3:Right, 4:Stay)
            action_B: Agent B's movement action
            comm_A: Communication signal from Agent A to B
            comm_B: Communication signal from Agent B to A

        Returns:
            observations: Tuple of (obs_A, obs_B), each 11-dimensional
            reward: +10 if both agents at target, +2 if one agent at target, -0.1 per step
            done: True if both agents at target or max steps reached
        """
        # Update positions
        new_pos_A = self._apply_action(self.agent_positions[0], action_A)
        new_pos_B = self._apply_action(self.agent_positions[1], action_B)
        
        # Check for collisions between agents
     
        self.agent_positions[0] = new_pos_A
        self.agent_positions[1] = new_pos_B
        
        # Update comms
        self.comm_signals = [comm_A, comm_B]
        
        # Check reward
        reward = -0.1
        at_target_A = (self.agent_positions[0] == self.target_pos)
        at_target_B = (self.agent_positions[1] == self.target_pos)
        
        done = False
        if at_target_A and at_target_B:
            reward = 10.0
            done = True
        elif at_target_A or at_target_B:
            reward = 2.0 # Bonus for one agent reaching
            
        self.step_count += 1
        if self.step_count >= self.max_steps:
            done = True
            
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)
        
        return (obs_A, obs_B), reward, done

    def _get_observation(self, agent_idx: int) -> np.ndarray:
        """
        Extract local observation for an agent.

        Args:
            agent_idx: Agent index (0 for A, 1 for B)

        Returns:
            observation: 11-dimensional vector
        """
        pos = self.agent_positions[agent_idx]
        other_idx = 1 - agent_idx
        other_pos = self.agent_positions[other_idx]
        
        # Extract 3x3 patch
        patch = []
        r, c = pos
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_size[0] and 0 <= nc < self.grid_size[1]:
                    patch.append(self.grid[nr, nc])
                else:
                    patch.append(-1) # Outside grid
        
        obs = np.array(patch, dtype=float)
        
        # Append comm signal from OTHER agent
        obs = np.append(obs, self.comm_signals[other_idx])
        
        # Append normalized distance
        dist = np.sqrt((pos[0] - other_pos[0])**2 + (pos[1] - other_pos[1])**2)
        max_dist = np.sqrt(self.grid_size[0]**2 + self.grid_size[1]**2)
        obs = np.append(obs, dist / max_dist)
        
        return obs.astype(np.float32)

    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        r, c = pos
        if not (0 <= r < self.grid_size[0] and 0 <= c < self.grid_size[1]):
            return False
        if self.grid[r, c] == 1: # Obstacle
            return False
        return True

    def _apply_action(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """
        Apply movement action to position.

        Args:
            pos: Current position (row, col)
            action: Movement action (0-4)

        Returns:
            new_pos: Updated position (stays same if invalid)
        """
        # 0: Up (-1, 0), 1: Down (+1, 0), 2: Left (0, -1), 3: Right (0, +1), 4: Stay
        deltas = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
        delta = deltas[action]
        
        new_pos = (pos[0] + delta[0], pos[1] + delta[1])
        
        if self._is_valid_position(new_pos):
            return new_pos
        return pos

    def _find_free_cells(self) -> List[Tuple[int, int]]:
        """
        Find all free cells in the grid.

        Returns:
            List of (row, col) positions that are free
        """
        free_cells = []
        for r in range(self.grid_size[0]):
            for c in range(self.grid_size[1]):
                if self.grid[r, c] != 1: # Not obstacle
                    free_cells.append((r, c))
        return free_cells

    def render(self) -> None:
        """
        Render current environment state.
        """
        print(f"Step: {self.step_count}")
        print(f"Comm A->B: {self.comm_signals[0]:.2f}, Comm B->A: {self.comm_signals[1]:.2f}")
        
        display_grid = np.full(self.grid_size, ' . ', dtype=object)
        
        for r in range(self.grid_size[0]):
            for c in range(self.grid_size[1]):
                if self.grid[r, c] == 1:
                    display_grid[r, c] = '###'
                elif self.grid[r, c] == 2:
                    display_grid[r, c] = ' T '
                    
        # Agents
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]
        
        if pos_A == pos_B:
            display_grid[pos_A] = 'AB '
        else:
            if display_grid[pos_A] == ' T ':
                display_grid[pos_A] = 'AT '
            else:
                display_grid[pos_A] = ' A '
                
            if display_grid[pos_B] == ' T ':
                display_grid[pos_B] = 'BT '
            else:
                display_grid[pos_B] = ' B '
                
        print("-" * (self.grid_size[1] * 3 + 2))
        for r in range(self.grid_size[0]):
            line = "|"
            for c in range(self.grid_size[1]):
                line += display_grid[r, c]
            line += "|"
            print(line)
        print("-" * (self.grid_size[1] * 3 + 2))