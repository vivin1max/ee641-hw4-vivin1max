"""
Evaluation script for multi-agent DQN.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
import os
from multi_agent_env import MultiAgentEnv
from models import AgentDQN


class MultiAgentEvaluator:
    """
    Evaluator for trained multi-agent system.
    """

    def __init__(self, checkpoint_path: str, render: bool = False):
        """
        Initialize evaluator.

        Args:
            checkpoint_path: Path to saved model checkpoint
            render: Whether to render episodes
        """
        self.render_env = render
        self.device = torch.device("cpu")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.args = checkpoint['args']
        
        # Initialize environment
        self.env = MultiAgentEnv(grid_size=tuple(self.args.grid_size), max_steps=self.args.max_steps)
        
        # Initialize agents
        self.agent_A = AgentDQN(input_dim=11, hidden_dim=self.args.hidden_dim).to(self.device)
        self.agent_B = AgentDQN(input_dim=11, hidden_dim=self.args.hidden_dim).to(self.device)
        
        self.agent_A.load_state_dict(checkpoint['agent_A'])
        self.agent_B.load_state_dict(checkpoint['agent_B'])
        
        self.agent_A.eval()
        self.agent_B.eval()

    def run_episode(self) -> dict:
        """
        Run single evaluation episode.

        Returns:
            Episode statistics and data
        """
        obs_A, obs_B = self.env.reset()
        done = False
        episode_reward = 0
        
        traj_A = [self.env.agent_positions[0]]
        traj_B = [self.env.agent_positions[1]]
        comm_history_A = []
        comm_history_B = []
        
        comm_A_val = 0.0
        comm_B_val = 0.0
        
        while not done:
            if self.render_env:
                self.env.render()
                
            # Masking logic
            masked_obs_A = obs_A.copy()
            masked_obs_B = obs_B.copy()
            
            if self.args.mode == 'independent':
                masked_obs_A[9] = 0.0; masked_obs_A[10] = 0.0
                masked_obs_B[9] = 0.0; masked_obs_B[10] = 0.0
            elif self.args.mode == 'comm':
                masked_obs_A[10] = 0.0
                masked_obs_B[10] = 0.0
                
            t_obs_A = torch.FloatTensor(masked_obs_A).unsqueeze(0).to(self.device)
            t_obs_B = torch.FloatTensor(masked_obs_B).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                q_A, c_A = self.agent_A(t_obs_A)
                q_B, c_B = self.agent_B(t_obs_B)
                
            action_A = q_A.argmax().item()
            action_B = q_B.argmax().item()
            new_comm_A = c_A.item()
            new_comm_B = c_B.item()
            
            (obs_A, obs_B), reward, done = self.env.step(action_A, action_B, new_comm_A, new_comm_B)
            
            episode_reward += reward
            traj_A.append(self.env.agent_positions[0])
            traj_B.append(self.env.agent_positions[1])
            comm_history_A.append(new_comm_A)
            comm_history_B.append(new_comm_B)
            
            comm_A_val = new_comm_A
            comm_B_val = new_comm_B
            
        success = (reward >= 10.0)
        
        return {
            'reward': episode_reward,
            'success': success,
            'traj_A': traj_A,
            'traj_B': traj_B,
            'comm_A': comm_history_A,
            'comm_B': comm_history_B,
            'target_pos': self.env.target_pos,
            'grid': self.env.grid.tolist()
        }

    def evaluate(self, num_episodes: int = 100):
        """
        Run full evaluation suite.
        """
        os.makedirs("results/evaluation_results", exist_ok=True)
        
        results = []
        for _ in range(num_episodes):
            results.append(self.run_episode())
            
        # Performance Analysis
        rewards = [r['reward'] for r in results]
        successes = [r['success'] for r in results]
        
        performance = {
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'success_rate': float(np.mean(successes))
        }
        
        with open("results/evaluation_results/performance.json", "w") as f:
            json.dump(performance, f, indent=4)
            
        print(f"Evaluation Results: {performance}")
        
        # Trajectory Visualization (for the last episode)
        last_episode = results[-1]
        self.plot_trajectories(last_episode, "results/evaluation_results/trajectories.png")
        
        # Communication Analysis
        self.analyze_communication(results, "results/evaluation_results/communication_analysis.json")

    def plot_trajectories(self, episode_data: dict, save_path: str):
        """
        Visualize agent trajectories.
        """
        grid = np.array(episode_data['grid'])
        traj_A = np.array(episode_data['traj_A'])
        traj_B = np.array(episode_data['traj_B'])
        target = episode_data['target_pos']
        
        plt.figure(figsize=(8, 8))
        plt.imshow(grid == 1, cmap='binary', alpha=0.2) # Obstacles
        plt.grid(True)
        
        # Plot paths
        plt.plot(traj_A[:, 1], traj_A[:, 0], 'b-', label='Agent A', alpha=0.7)
        plt.plot(traj_B[:, 1], traj_B[:, 0], 'r-', label='Agent B', alpha=0.7)
        
        # Start/End
        plt.scatter(traj_A[0, 1], traj_A[0, 0], c='b', marker='o', s=100, label='Start A')
        plt.scatter(traj_B[0, 1], traj_B[0, 0], c='r', marker='o', s=100, label='Start B')
        plt.scatter(target[1], target[0], c='g', marker='*', s=200, label='Target')
        
        plt.legend()
        plt.title(f"Agent Trajectories (Success: {episode_data['success']})")
        plt.savefig(save_path)
        plt.close()

    def analyze_communication(self, results: list, save_path: str):
        """
        Analyze communication patterns.
        """
        # Simple analysis: Mean/Std of signals
        all_comm_A = np.concatenate([r['comm_A'] for r in results])
        all_comm_B = np.concatenate([r['comm_B'] for r in results])
        
        analysis = {
            'agent_A_mean': float(np.mean(all_comm_A)),
            'agent_A_std': float(np.std(all_comm_A)),
            'agent_B_mean': float(np.mean(all_comm_B)),
            'agent_B_std': float(np.std(all_comm_B))
        }
        
        with open(save_path, "w") as f:
            json.dump(analysis, f, indent=4)

    def plot_communication_heatmap(self, num_samples: int = 500):
        """
        Plot communication signal heatmaps for both agents.
        
        Args:
            num_samples: Number of environment resets to sample
        """
        grid_size = self.env.grid_size
        comm_map_A = np.zeros(grid_size)
        comm_map_B = np.zeros(grid_size)
        count_map_A = np.zeros(grid_size)
        count_map_B = np.zeros(grid_size)
        
        # Sample communication signals across many resets
        for _ in range(num_samples):
            obs_A, obs_B = self.env.reset()
            pos_A = tuple(self.env.agent_positions[0])
            pos_B = tuple(self.env.agent_positions[1])
            
            # Apply masking
            masked_obs_A = obs_A.copy()
            masked_obs_B = obs_B.copy()
            
            if self.args.mode == 'independent':
                masked_obs_A[9] = 0.0; masked_obs_A[10] = 0.0
                masked_obs_B[9] = 0.0; masked_obs_B[10] = 0.0
            elif self.args.mode == 'comm':
                masked_obs_A[10] = 0.0
                masked_obs_B[10] = 0.0
            
            # Get communication signals
            with torch.no_grad():
                t_obs_A = torch.FloatTensor(masked_obs_A).unsqueeze(0).to(self.device)
                t_obs_B = torch.FloatTensor(masked_obs_B).unsqueeze(0).to(self.device)
                
                _, comm_A = self.agent_A(t_obs_A)
                _, comm_B = self.agent_B(t_obs_B)
                
                comm_map_A[pos_A] += comm_A.item()
                comm_map_B[pos_B] += comm_B.item()
                count_map_A[pos_A] += 1
                count_map_B[pos_B] += 1
        
        # Average the signals
        comm_map_A = np.divide(comm_map_A, count_map_A, where=count_map_A > 0)
        comm_map_B = np.divide(comm_map_B, count_map_B, where=count_map_B > 0)
        
        # Plot heatmaps
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        im1 = ax1.imshow(comm_map_A, cmap='hot', interpolation='nearest')
        ax1.set_title('Agent A Communication Heatmap', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Column')
        ax1.set_ylabel('Row')
        plt.colorbar(im1, ax=ax1, label='Avg Communication Signal')
        
        im2 = ax2.imshow(comm_map_B, cmap='hot', interpolation='nearest')
        ax2.set_title('Agent B Communication Heatmap', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Column')
        ax2.set_ylabel('Row')
        plt.colorbar(im2, ax=ax2, label='Avg Communication Signal')
        
        plt.tight_layout()
        plt.savefig('results/evaluation_results/comm_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("Saved communication heatmap to results/evaluation_results/comm_heatmap.png")

    def test_generalization(self, num_configs: int = 5, episodes_per_config: int = 20):
        """
        Test generalization to new obstacle configurations.
        
        Args:
            num_configs: Number of different obstacle configurations to test
            episodes_per_config: Number of episodes per configuration
            
        Returns:
            Summary dict with generalization results
        """
        generalization_results = []
        
        for config_idx in range(num_configs):
            # Create new environment with different seed
            test_env = MultiAgentEnv(
                grid_size=tuple(self.args.grid_size),
                max_steps=self.args.max_steps,
                seed=1000 + config_idx  # Different seed for new obstacles
            )
            
            config_rewards = []
            config_successes = []
            
            for _ in range(episodes_per_config):
                obs_A, obs_B = test_env.reset()
                done = False
                episode_reward = 0
                
                while not done:
                    # Apply masking
                    masked_obs_A = obs_A.copy()
                    masked_obs_B = obs_B.copy()
                    
                    if self.args.mode == 'independent':
                        masked_obs_A[9] = 0.0; masked_obs_A[10] = 0.0
                        masked_obs_B[9] = 0.0; masked_obs_B[10] = 0.0
                    elif self.args.mode == 'comm':
                        masked_obs_A[10] = 0.0
                        masked_obs_B[10] = 0.0
                    
                    # Greedy action selection
                    with torch.no_grad():
                        t_obs_A = torch.FloatTensor(masked_obs_A).unsqueeze(0).to(self.device)
                        t_obs_B = torch.FloatTensor(masked_obs_B).unsqueeze(0).to(self.device)
                        
                        q_A, c_A = self.agent_A(t_obs_A)
                        q_B, c_B = self.agent_B(t_obs_B)
                        
                        action_A = q_A.argmax().item()
                        action_B = q_B.argmax().item()
                        new_comm_A = c_A.item()
                        new_comm_B = c_B.item()
                    
                    (obs_A, obs_B), reward, done = test_env.step(action_A, action_B, new_comm_A, new_comm_B)
                    episode_reward += reward
                
                config_rewards.append(episode_reward)
                config_successes.append(reward >= 10.0)
            
            config_result = {
                'config_id': config_idx,
                'mean_reward': float(np.mean(config_rewards)),
                'success_rate': float(np.mean(config_successes))
            }
            generalization_results.append(config_result)
        
        # Compute overall statistics
        summary = {
            'num_configs': num_configs,
            'episodes_per_config': episodes_per_config,
            'configs': generalization_results,
            'overall_mean_reward': float(np.mean([c['mean_reward'] for c in generalization_results])),
            'overall_success_rate': float(np.mean([c['success_rate'] for c in generalization_results]))
        }
        
        # Save results
        with open('results/evaluation_results/generalization.json', 'w') as f:
            json.dump(summary, f, indent=4)
        
        print(f"Generalization test complete: {summary['overall_success_rate']:.2%} success rate")
        
        return summary


def load_trained_models(checkpoint_path: str):
    """
    Load trained agent models from checkpoint.
    
    Args:
        checkpoint_path: Path to saved checkpoint
        
    Returns:
        Tuple of (agent_A, agent_B, args)
    """
    device = torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    args = checkpoint['args']
    
    # Initialize agents
    agent_A = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(device)
    agent_B = AgentDQN(input_dim=11, hidden_dim=args.hidden_dim).to(device)
    
    # Load weights
    agent_A.load_state_dict(checkpoint['agent_A'])
    agent_B.load_state_dict(checkpoint['agent_B'])
    
    agent_A.eval()
    agent_B.eval()
    
    return agent_A, agent_B, args


def create_evaluation_report(performance: dict, comm_analysis: dict, generalization: dict):
    """
    Create comprehensive evaluation report.
    
    Args:
        performance: Performance metrics
        comm_analysis: Communication analysis results
        generalization: Generalization test results
    """
    report = {
        'performance_metrics': performance,
        'communication_analysis': comm_analysis,
        'generalization_results': generalization
    }
    
    with open('results/evaluation_results/evaluation_report.json', 'w') as f:
        json.dump(report, f, indent=4)
    
    print("Saved comprehensive evaluation report to results/evaluation_results/evaluation_report.json")


def main():
    """
    Main evaluation function.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--num_episodes', type=int, default=100, help='Number of episodes')
    parser.add_argument('--render', action='store_true', help='Render episodes')
    
    args = parser.parse_args()
    
    # Load models
    agent_A, agent_B, train_args = load_trained_models(args.checkpoint)
    
    # Create environment
    env = MultiAgentEnv(grid_size=tuple(train_args.grid_size), max_steps=train_args.max_steps)
    
    # Create evaluator
    evaluator = MultiAgentEvaluator(args.checkpoint, args.render)
    
    # Run evaluation suite
    print("Running performance evaluation...")
    evaluator.evaluate(args.num_episodes)
    
    print("\nGenerating communication heatmap...")
    evaluator.plot_communication_heatmap(num_samples=500)
    
    print("\nTesting generalization...")
    generalization_results = evaluator.test_generalization(num_configs=5, episodes_per_config=20)
    
    # Load results for report
    with open('results/evaluation_results/performance.json', 'r') as f:
        performance = json.load(f)
    
    with open('results/evaluation_results/communication_analysis.json', 'r') as f:
        comm_analysis = json.load(f)
    
    # Create comprehensive report
    print("\nCreating evaluation report...")
    create_evaluation_report(performance, comm_analysis, generalization_results)
    
    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()