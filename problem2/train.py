"""
Training script for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import argparse
import json
import os
from typing import Tuple, Optional
from multi_agent_env import MultiAgentEnv
from models import AgentDQN
from replay_buffer import ReplayBuffer


def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    """
    Apply masking to observation based on ablation mode.

    Args:
        obs: 11-dimensional observation vector
        mode: One of 'independent', 'comm', 'full'

    Returns:
        Masked observation
    """
    masked_obs = obs.copy()
    # Obs format: [0-8: grid, 9: comm, 10: dist]
    
    if mode == 'independent':
        # Mask communication (9) and distance (10)
        masked_obs[9] = 0.0
        masked_obs[10] = 0.0
    elif mode == 'comm':
        # Mask distance (10) only, keep comm
        masked_obs[10] = 0.0
    elif mode == 'full':
        # No masking
        pass
        
    return masked_obs


class MultiAgentTrainer:
    """
    Trainer for multi-agent DQN system.

    Handles training loop, exploration, and network updates.
    """

    def __init__(self, env: MultiAgentEnv, args):
        """
        Initialize trainer.

        Args:
            env: Multi-agent environment
            args: Training arguments
        """
        self.env = env
        self.args = args

        # Use CPU for small networks
        self.device = torch.device("cpu")

        # Initialize networks for both agents
        self.agent_A = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(self.device)
        self.agent_B = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(self.device)
        
        self.target_A = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(self.device)
        self.target_B = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(self.device)
        
        self.target_A.load_state_dict(self.agent_A.state_dict())
        self.target_B.load_state_dict(self.agent_B.state_dict())
        
        # Optimizers
        self.optimizer_A = optim.Adam(self.agent_A.parameters(), lr=args.lr)
        self.optimizer_B = optim.Adam(self.agent_B.parameters(), lr=args.lr)
        
        # Replay buffer
        self.buffer = ReplayBuffer(capacity=10000)
        
        # Epsilon
        self.epsilon = args.epsilon_start

    def select_action(self, state: np.ndarray, network: nn.Module,
                      epsilon: float) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Agent observation (11-dimensional, may need masking)
            network: Agent's DQN
            epsilon: Exploration probability

        Returns:
            action: Selected action
            comm_signal: Communication signal
        """
        # Apply masking
        masked_state = apply_observation_mask(state, self.args.mode)
        state_tensor = torch.FloatTensor(masked_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values, comm_signal = network(state_tensor)
            
        if np.random.random() < epsilon:
            action = np.random.randint(0, 5)
        else:
            action = q_values.argmax().item()
            
        return action, comm_signal.item()

    def update_networks(self, batch_size: int) -> float:
        """
        Sample batch and update both agent networks.

        Args:
            batch_size: Size of training batch

        Returns:
            loss: Combined loss value
        """
        if len(self.buffer) < batch_size:
            return 0.0
            
        batch = self.buffer.sample(batch_size)
        
        # Unpack batch
        obs_A, obs_B, act_A, act_B, comm_A, comm_B, reward, next_obs_A, next_obs_B, done = batch
        
        # Apply masking to observations
        obs_A = np.array([apply_observation_mask(o, self.args.mode) for o in obs_A])
        obs_B = np.array([apply_observation_mask(o, self.args.mode) for o in obs_B])
        next_obs_A = np.array([apply_observation_mask(o, self.args.mode) for o in next_obs_A])
        next_obs_B = np.array([apply_observation_mask(o, self.args.mode) for o in next_obs_B])
        
        # Convert to tensors
        obs_A = torch.FloatTensor(obs_A).to(self.device)
        obs_B = torch.FloatTensor(obs_B).to(self.device)
        act_A = torch.LongTensor(act_A).to(self.device)
        act_B = torch.LongTensor(act_B).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_obs_A = torch.FloatTensor(next_obs_A).to(self.device)
        next_obs_B = torch.FloatTensor(next_obs_B).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        
        # Compute Q(s,a)
        q_A, _ = self.agent_A(obs_A)
        q_B, _ = self.agent_B(obs_B)
        
        q_A = q_A.gather(1, act_A.unsqueeze(1)).squeeze(1)
        q_B = q_B.gather(1, act_B.unsqueeze(1)).squeeze(1)
        
        # Compute Target Q
        with torch.no_grad():
            next_q_A, _ = self.target_A(next_obs_A)
            next_q_B, _ = self.target_B(next_obs_B)
            
            max_next_q_A = next_q_A.max(1)[0]
            max_next_q_B = next_q_B.max(1)[0]
            
            target_A = reward + (1 - done) * self.args.gamma * max_next_q_A
            target_B = reward + (1 - done) * self.args.gamma * max_next_q_B
            
        # Loss
        loss_A = F.mse_loss(q_A, target_A)
        loss_B = F.mse_loss(q_B, target_B)
        total_loss = loss_A + loss_B
        
        # Optimize
        self.optimizer_A.zero_grad()
        self.optimizer_B.zero_grad()
        total_loss.backward()
        self.optimizer_A.step()
        self.optimizer_B.step()
        
        return total_loss.item()

    def train_episode(self) -> Tuple[float, bool]:
        """
        Run one training episode.

        Returns:
            episode_reward: Total reward for episode
            success: Whether agents reached target
        """
        obs_A, obs_B = self.env.reset()
        episode_reward = 0
        done = False
        
        # Initial comms are 0
        comm_A_val = 0.0
        comm_B_val = 0.0
        
        while not done:
            # Select actions
         
            action_A, new_comm_A = self.select_action(obs_A, self.agent_A, self.epsilon)
            action_B, new_comm_B = self.select_action(obs_B, self.agent_B, self.epsilon)
            
            # Step
            (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, new_comm_A, new_comm_B)
            
            # Store transition
            self.buffer.push(obs_A, obs_B, action_A, action_B, new_comm_A, new_comm_B, 
                             reward, next_obs_A, next_obs_B, done)
            
            # Update
            self.update_networks(self.args.batch_size)
            
            episode_reward += reward
            obs_A = next_obs_A
            obs_B = next_obs_B
            
            comm_A_val = new_comm_A
            comm_B_val = new_comm_B
            
        success = (reward >= 10.0) # Assuming +10 is success reward
        return episode_reward, success

    def train(self) -> None:
        """
        Main training loop.
        """
        os.makedirs(os.path.join(self.args.output_dir, "agent_models"), exist_ok=True)
        os.makedirs(os.path.join(self.args.output_dir, "training_logs"), exist_ok=True)
        
        rewards = []
        successes = []
        
        for episode in range(self.args.num_episodes):
            reward, success = self.train_episode()
            rewards.append(reward)
            successes.append(success)
            
            # Decay epsilon
            if self.epsilon > self.args.epsilon_end:
                self.epsilon *= self.args.epsilon_decay
                
            # Update target networks
            if episode % self.args.target_update == 0:
                self.target_A.load_state_dict(self.agent_A.state_dict())
                self.target_B.load_state_dict(self.agent_B.state_dict())
                
            # Log
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(rewards[-100:])
                success_rate = np.mean(successes[-100:])
                print(f"Episode {episode+1}/{self.args.num_episodes} | Reward: {avg_reward:.2f} | Success: {success_rate:.2f} | Epsilon: {self.epsilon:.2f}")
                
            # Save checkpoint
            if (episode + 1) % self.args.save_freq == 0:
                torch.save({
                    'agent_A': self.agent_A.state_dict(),
                    'agent_B': self.agent_B.state_dict(),
                    'args': self.args
                }, os.path.join(self.args.output_dir, f"agent_models/checkpoint_{episode+1}.pth"))
                
        # Save final model
        torch.save({
            'agent_A': self.agent_A.state_dict(),
            'agent_B': self.agent_B.state_dict(),
            'args': self.args
        }, os.path.join(self.args.output_dir, "agent_models/final_model.pth"))
        
        # Save logs
        with open(os.path.join(self.args.output_dir, "training_logs/training_stats.json"), "w") as f:
            json.dump({'rewards': rewards, 'successes': [bool(s) for s in successes]}, f)
            
        # Save TorchScript model 
        try:
            dummy_input = torch.randn(1, 11).to(self.device)
            scripted_A = torch.jit.trace(self.agent_A, dummy_input)
            scripted_A.save(os.path.join(self.args.output_dir, "agent_models/dqn_net.pt"))
        except Exception as e:
            print(f"Warning: Could not save TorchScript model: {e}")

    def evaluate(self, num_episodes: int = 10) -> Tuple[float, float]:
        """
        Evaluate current policy.

        Args:
            num_episodes: Number of evaluation episodes

        Returns:
            mean_reward: Average reward
            success_rate: Fraction of successful episodes
        """
        total_reward = 0
        success_count = 0
        
        for _ in range(num_episodes):
            obs_A, obs_B = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Greedy action selection
                action_A, comm_A = self.select_action(obs_A, self.agent_A, epsilon=0.0)
                action_B, comm_B = self.select_action(obs_B, self.agent_B, epsilon=0.0)
                
                (obs_A, obs_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)
                episode_reward += reward
                
            total_reward += episode_reward
            if reward >= 10.0:
                success_count += 1
                
        return total_reward / num_episodes, success_count / num_episodes


def main():
    """
    Parse arguments and run training.
    """
    parser = argparse.ArgumentParser(description='Train Multi-Agent DQN')

    # Environment parameters
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                       help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                       help='Maximum steps per episode')

    # Training parameters
    parser.add_argument('--num_episodes', type=int, default=5000,
                       help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')

    # Exploration parameters
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                       help='Final exploration rate')
    parser.add_argument('--epsilon_decay', type=float, default=0.995,
                       help='Epsilon decay rate')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden layer size')
    parser.add_argument('--target_update', type=int, default=100,
                       help='Target network update frequency')

    # Ablation study mode
    parser.add_argument('--mode', type=str, default='full',
                       choices=['independent', 'comm', 'full'],
                       help='Information mode: independent (mask comm+dist), '
                            'comm (mask dist only), full (no masking)')

    # Other parameters
    parser.add_argument('--seed', type=int, default=641,
                       help='Random seed')
    parser.add_argument('--save_freq', type=int, default=500,
                       help='Model save frequency')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save results')

    args = parser.parse_args()

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Create environment
    env = MultiAgentEnv(grid_size=tuple(args.grid_size), max_steps=args.max_steps, seed=args.seed)
    
    # Create trainer
    trainer = MultiAgentTrainer(env, args)
    
    # Run training
    print(f"Starting training with mode={args.mode}...")
    trainer.train()
    
    # Final evaluation
    mean_reward, success_rate = trainer.evaluate(num_episodes=100)
    print(f"Final Evaluation | Reward: {mean_reward:.2f} | Success Rate: {success_rate:.2f}")


if __name__ == '__main__':
    main()