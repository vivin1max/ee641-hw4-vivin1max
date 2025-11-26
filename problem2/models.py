"""
DQN architecture for multi-agent coordination.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AgentDQN(nn.Module):
    """
    Neural network for agent policy and communication.
    
    Inputs:
        - Local observation (flattened 3x3 patch)
        - Communication signal from other agent
        - Relative distance info
        
    Outputs:
        - Q-values for movement actions
        - Communication signal to send
    """

    def __init__(self, input_dim: int = 11, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize network.

        Args:
            input_dim: Dimension of observation vector
            hidden_dim: Size of hidden layers
            num_actions: Number of movement actions
        """
        super(AgentDQN, self).__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Q-value head
        self.q_head = nn.Linear(hidden_dim, num_actions)
        
        # Communication head (outputs a scalar signal)
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Observation tensor

        Returns:
            q_values: Q-values for actions
            comm_signal: Communication signal
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        q_values = self.q_head(x)
        
        # Use sigmoid for communication to bound it between 0 and 1 
        comm_signal = torch.sigmoid(self.comm_head(x))
        
        return q_values, comm_signal


class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture for improved value estimation.

    Separates value and advantage streams for better learning.
    """

    def __init__(self, input_dim: int = 11, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize Dueling DQN.

        Args:
            input_dim: Dimension of input observation
            hidden_dim: Number of hidden units
            num_actions: Number of discrete actions
        """
        super(DuelingDQN, self).__init__()

        # Shared feature layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Value stream
        self.value_stream = nn.Linear(hidden_dim, 1)
        
        # Advantage stream
        self.advantage_stream = nn.Linear(hidden_dim, num_actions)
        
        # Communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with dueling architecture.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            q_values: Combined Q-values [batch_size, num_actions]
            comm_signal: Communication signal in [0,1] [batch_size, 1]
        """
        # Compute shared features
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        # Compute state value V(s)
        value = self.value_stream(x)
        
        # Compute advantages A(s,a)
        advantages = self.advantage_stream(x)
        
        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        
        # Compute communication signal
        comm_signal = torch.sigmoid(self.comm_head(x))
        
        return q_values, comm_signal