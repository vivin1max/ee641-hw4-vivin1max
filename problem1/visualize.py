import numpy as np
import matplotlib.pyplot as plt
import os


class GridWorldVisualizer:
    def __init__(self, grid_size: int = 5):
        self.grid_size = grid_size
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]
        
        self.action_arrows = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        os.makedirs("results/visualizations", exist_ok=True)

    def plot_value_function(self, values: np.ndarray, title: str = "Value Function") -> None:
        V_grid = values.reshape(self.grid_size, self.grid_size)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(V_grid, cmap='viridis', interpolation='nearest')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Value', rotation=270, labelpad=20)
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) == self.start_pos:
                    ax.text(j, i, 'S', ha='center', va='center', color='white', fontsize=16, fontweight='bold')
                elif (i, j) == self.goal_pos:
                    ax.text(j, i, 'G', ha='center', va='center', color='white', fontsize=16, fontweight='bold')
                elif (i, j) in self.obstacles:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=True, color='black', alpha=0.7))
                elif (i, j) in self.penalties:
                    ax.text(j, i, 'P', ha='center', va='center', color='yellow', fontsize=16, fontweight='bold')
        
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        
        plt.tight_layout()
        plt.savefig(f"results/visualizations/{title.lower().replace(' ', '_')}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_policy(self, policy: np.ndarray, title: str = "Optimal Policy") -> None:
        policy_grid = policy.reshape(self.grid_size, self.grid_size)
        
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(np.zeros((self.grid_size, self.grid_size)), cmap='gray_r', vmin=0, vmax=1)
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) in self.obstacles:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=True, color='black', alpha=0.7))
                elif (i, j) == self.goal_pos:
                    ax.text(j, i, 'G', ha='center', va='center', color='green', fontsize=20, fontweight='bold')
                elif (i, j) == self.start_pos:
                    ax.text(j, i, 'S', ha='center', va='center', color='blue', fontsize=16, fontweight='bold')
                    action = policy_grid[i, j]
                    ax.text(j+0.3, i-0.3, self.action_arrows[action], ha='center', va='center', 
                           color='blue', fontsize=14)
                elif (i, j) in self.penalties:
                    ax.text(j, i, 'P', ha='center', va='center', color='red', fontsize=16, fontweight='bold')
                    action = policy_grid[i, j]
                    ax.text(j+0.3, i-0.3, self.action_arrows[action], ha='center', va='center', 
                           color='red', fontsize=14)
                else:
                    action = policy_grid[i, j]
                    ax.text(j, i, self.action_arrows[action], ha='center', va='center', 
                           color='black', fontsize=18)
        
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"results/visualizations/{title.lower().replace(' ', '_')}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_q_function(self, q_values: np.ndarray, title: str = "Q-Function") -> None:
        action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for a in range(4):
            Q_grid = q_values[:, a].reshape(self.grid_size, self.grid_size)
            
            im = axes[a].imshow(Q_grid, cmap='viridis', interpolation='nearest')
            plt.colorbar(im, ax=axes[a])
            
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if (i, j) == self.start_pos:
                        axes[a].text(j, i, 'S', ha='center', va='center', color='white', fontsize=12, fontweight='bold')
                    elif (i, j) == self.goal_pos:
                        axes[a].text(j, i, 'G', ha='center', va='center', color='white', fontsize=12, fontweight='bold')
                    elif (i, j) in self.obstacles:
                        axes[a].add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=True, color='black', alpha=0.7))
                    elif (i, j) in self.penalties:
                        axes[a].text(j, i, 'P', ha='center', va='center', color='yellow', fontsize=12, fontweight='bold')
            
            axes[a].set_title(f'Q-values for {action_names[a]}', fontweight='bold')
            axes[a].set_xticks(range(self.grid_size))
            axes[a].set_yticks(range(self.grid_size))
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"results/visualizations/{title.lower().replace(' ', '_').replace('-', '_')}.png", dpi=150, bbox_inches='tight')
        plt.close()

    def plot_convergence(self, vi_history: list, qi_history: list) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(range(1, len(vi_history) + 1), vi_history, label='Value Iteration', linewidth=2, marker='o', markersize=4)
        ax.plot(range(1, len(qi_history) + 1), qi_history, label='Q-Iteration', linewidth=2, marker='s', markersize=4)
        
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Max Bellman Error', fontsize=12)
        ax.set_title('Convergence Comparison', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("results/visualizations/convergence.png", dpi=150, bbox_inches='tight')
        plt.close()

    def create_comparison_figure(self, vi_values: np.ndarray, qi_values: np.ndarray,
                                 vi_policy: np.ndarray, qi_policy: np.ndarray) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # VI Value Function
        V_grid = vi_values.reshape(self.grid_size, self.grid_size)
        im1 = axes[0, 0].imshow(V_grid, cmap='viridis', interpolation='nearest')
        plt.colorbar(im1, ax=axes[0, 0])
        axes[0, 0].set_title('VI: Value Function', fontweight='bold')
        self._mark_special_cells(axes[0, 0])
        
        # QI Value Function
        V_grid_qi = qi_values.reshape(self.grid_size, self.grid_size)
        im2 = axes[0, 1].imshow(V_grid_qi, cmap='viridis', interpolation='nearest')
        plt.colorbar(im2, ax=axes[0, 1])
        axes[0, 1].set_title('QI: Value Function', fontweight='bold')
        self._mark_special_cells(axes[0, 1])
        
        # VI Policy
        axes[1, 0].imshow(np.zeros((self.grid_size, self.grid_size)), cmap='gray_r', vmin=0, vmax=1)
        self._draw_policy_arrows(axes[1, 0], vi_policy.reshape(self.grid_size, self.grid_size))
        axes[1, 0].set_title('VI: Policy', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # QI Policy
        axes[1, 1].imshow(np.zeros((self.grid_size, self.grid_size)), cmap='gray_r', vmin=0, vmax=1)
        self._draw_policy_arrows(axes[1, 1], qi_policy.reshape(self.grid_size, self.grid_size))
        axes[1, 1].set_title('QI: Policy', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        policies_match = np.array_equal(vi_policy, qi_policy)
        fig.suptitle(f'Value Iteration vs Q-Iteration\n(Policies Match: {policies_match})', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig("results/visualizations/comparison.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _mark_special_cells(self, ax):
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) == self.start_pos:
                    ax.text(j, i, 'S', ha='center', va='center', color='white', fontsize=12, fontweight='bold')
                elif (i, j) == self.goal_pos:
                    ax.text(j, i, 'G', ha='center', va='center', color='white', fontsize=12, fontweight='bold')
                elif (i, j) in self.obstacles:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=True, color='black', alpha=0.7))
                elif (i, j) in self.penalties:
                    ax.text(j, i, 'P', ha='center', va='center', color='yellow', fontsize=12, fontweight='bold')
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))

    def _draw_policy_arrows(self, ax, policy_grid):
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) in self.obstacles:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=True, color='black', alpha=0.7))
                elif (i, j) == self.goal_pos:
                    ax.text(j, i, 'G', ha='center', va='center', color='green', fontsize=16, fontweight='bold')
                elif (i, j) in self.penalties:
                    ax.text(j, i, 'P', ha='center', va='center', color='red', fontsize=14, fontweight='bold')
                else:
                    action = policy_grid[i, j]
                    ax.text(j, i, self.action_arrows[action], ha='center', va='center', 
                           color='black', fontsize=16)
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))


def visualize_results():
    print("Loading results...")
    
    vi_data = np.load("results/value_function.npz")
    qi_data = np.load("results/q_function.npz")
    
    vi_values = vi_data["V"]
    vi_policy = vi_data["policy"]
    vi_history = vi_data["history"]
    vi_iters = vi_data["iterations"]
    
    qi_q_values = qi_data["Q"]
    qi_policy = qi_data["policy"]
    qi_history = qi_data["history"]
    qi_iters = qi_data["iterations"]
    qi_values = np.max(qi_q_values, axis=1)
    
    print(f"Value Iteration: {vi_iters} iterations")
    print(f"Q-Iteration: {qi_iters} iterations")
    print(f"Policies match: {np.array_equal(vi_policy, qi_policy)}")
    
    viz = GridWorldVisualizer(grid_size=5)
    
    print("\nGenerating visualizations...")
    viz.plot_value_function(vi_values, title="Value Function")
    print("  -> Value function heatmap")
    
    viz.plot_policy(vi_policy, title="Policy")
    print("  -> Policy arrows")
    
    viz.plot_q_function(qi_q_values, title="Q-Function")
    print("  -> Q-function heatmaps")
    
    viz.plot_convergence(vi_history, qi_history)
    print("  -> Convergence curves")
    
    viz.create_comparison_figure(vi_values, qi_values, vi_policy, qi_policy)
    print("  -> Comparison figure")
    
    print("\nAll visualizations saved to results/visualizations/")


if __name__ == "__main__":
    visualize_results()