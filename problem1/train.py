import argparse
import os
import numpy as np
from environment import GridWorldEnv
from value_iteration import ValueIteration
from q_iteration import QIteration


def train(args):
    os.makedirs("results", exist_ok=True)
    np.random.seed(args.seed)
    
    env = GridWorldEnv(seed=args.seed)
    
    # Value Iteration
    print(f"Running Value Iteration (gamma={args.gamma}, epsilon={args.epsilon})...")
    vi = ValueIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    V_vi, vi_iters = vi.solve(max_iterations=args.max_iter)
    policy_vi = vi.extract_policy(V_vi)
    
    np.savez(
        "results/value_function.npz",
        V=V_vi,
        policy=policy_vi,
        history=np.array(vi.history),
        iterations=vi_iters,
    )
    print(f"Value Iteration converged in {vi_iters} iterations.")
    
    # Q-Iteration
    print(f"Running Q-Iteration (gamma={args.gamma}, epsilon={args.epsilon})...")
    qi = QIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    Q_qi, qi_iters = qi.solve(max_iterations=args.max_iter)
    policy_qi = qi.extract_policy(Q_qi)
    
    np.savez(
        "results/q_function.npz",
        Q=Q_qi,
        policy=policy_qi,
        history=np.array(qi.history),
        iterations=qi_iters,
    )
    print(f"Q-Iteration converged in {qi_iters} iterations.")
    
    np.savez("results/optimal_policy.npz", policy=policy_vi)
    
    print(f"\nPolicies identical: {np.array_equal(policy_vi, policy_qi)}")
    print("All results saved to results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Problem 1 Training")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--epsilon", type=float, default=1e-4, help="Convergence threshold")
    parser.add_argument("--max-iter", type=int, default=1000, help="Maximum iterations")
    parser.add_argument("--seed", type=int, default=641, help="Random seed")
    
    args = parser.parse_args()
    train(args)