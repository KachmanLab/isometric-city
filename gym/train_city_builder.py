"""
Training script for City Builder RL agents
Supports multiple RL algorithms: PPO, DQN, A2C
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import gymnasium as gym
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt
from pathlib import Path
import json

from city_builder_env import SimplifiedCityEnv, IsometricCityEnv
from trajectory_callback import TrajectoryRecorderCallback, BestTrajectoryCallback


class CityBuilderCallback(BaseCallback):
    """Custom callback for monitoring training progress"""
    
    def __init__(self, verbose: int = 0, log_freq: int = 100):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_populations = []
        self.episode_budgets = []
        
    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            # Log metrics
            if len(self.episode_rewards) > 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_population = np.mean(self.episode_populations[-100:])
                
                print(f"\nStep: {self.n_calls}")
                print(f"Avg Reward (last 100): {avg_reward:.2f}")
                print(f"Avg Population (last 100): {avg_population:.0f}")
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout"""
        # Collect episode statistics if available
        if hasattr(self.locals, 'infos'):
            for info in self.locals.get('infos', []):
                if 'episode' in info:
                    self.episode_rewards.append(info['episode']['r'])
                if 'population' in info:
                    self.episode_populations.append(info['population'])
                if 'budget' in info:
                    self.episode_budgets.append(info['budget'])


class CustomCNN(nn.Module):
    """
    Custom CNN feature extractor for processing the city grid.
    Designed to capture spatial patterns in city layout.
    """
    
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__()
        
        # Calculate input dimensions
        grid_shape = observation_space['grid'].shape
        n_input_channels = 1  # Single channel for building types
        
        self.cnn = nn.Sequential(
            # First conv block
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Second conv block
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Third conv block
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            
            # Flatten
            nn.Flatten()
        )
        
        # Calculate CNN output size
        with torch.no_grad():
            sample_input = torch.zeros(1, n_input_channels, *grid_shape)
            cnn_output_size = self.cnn(sample_input).shape[1]
        
        # Additional features from metrics and budget
        additional_features = 2  # budget + population
        
        # Final feature combination
        self.linear = nn.Sequential(
            nn.Linear(cnn_output_size + additional_features, features_dim),
            nn.ReLU()
        )
        
        self.features_dim = features_dim
    
    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Process grid through CNN
        grid = observations['grid'].unsqueeze(1).float()  # Add channel dimension
        cnn_features = self.cnn(grid)
        
        # Concatenate with additional features
        budget = observations['budget'].float()
        population = observations['population'].float()
        
        combined_features = torch.cat([
            cnn_features,
            budget,
            population
        ], dim=1)
        
        return self.linear(combined_features)


def create_policy_kwargs() -> Dict[str, Any]:
    """Create policy keyword arguments with custom network architecture"""
    return {
        'features_extractor_class': CustomCNN,
        'features_extractor_kwargs': {'features_dim': 256},
        'net_arch': [dict(pi=[256, 128], vf=[256, 128])]
    }


def train_ppo(
    env_id: str = "SimplifiedCity",
    total_timesteps: int = 500000,
    n_envs: int = 4,
    save_path: str = "./models/ppo_city_builder",
    log_path: str = "./logs/ppo",
    record_trajectories: bool = False,
    record_freq: int = 10,
    record_best_only: bool = False
) -> PPO:
    """
    Train a PPO agent on the city builder environment.
    
    PPO (Proximal Policy Optimization) is well-suited for this task because:
    - Handles continuous and discrete action spaces
    - Stable training with good sample efficiency
    - Works well with sparse rewards
    """
    print("=" * 50)
    print("Training PPO Agent")
    print("=" * 50)
    
    # Create vectorized environment
    env = make_vec_env(
        lambda: SimplifiedCityEnv(render_mode=None),
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv
    )
    
    # Create eval environment
    eval_env = SimplifiedCityEnv(render_mode=None)
    
    # Initialize PPO agent
    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        verbose=1,
        tensorboard_log=log_path,
        policy_kwargs=create_policy_kwargs()
    )
    
    # Create callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=log_path,
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    city_callback = CityBuilderCallback(verbose=1, log_freq=1000)

    # Setup callbacks list
    callbacks = [eval_callback, city_callback]

    # Add trajectory recording if requested
    if record_trajectories:
        if record_best_only:
            traj_callback = BestTrajectoryCallback(
                save_dir="./trajectories/best",
                top_n=10,
                verbose=1
            )
        else:
            traj_callback = TrajectoryRecorderCallback(
                save_dir="./trajectories",
                record_freq=record_freq,
                max_episodes=100,
                verbose=1
            )
        callbacks.append(traj_callback)
        print(f"Trajectory recording enabled: {'best 10 only' if record_best_only else f'every {record_freq} episodes'}")

    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    Path(save_path).mkdir(parents=True, exist_ok=True)
    model.save(f"{save_path}/final_model")
    
    print(f"\nTraining complete! Model saved to {save_path}")
    
    return model


def train_dqn(
    env_id: str = "SimplifiedCity",
    total_timesteps: int = 300000,
    save_path: str = "./models/dqn_city_builder",
    log_path: str = "./logs/dqn"
) -> DQN:
    """
    Train a DQN agent on the city builder environment.
    
    DQN works well for discrete action spaces and can learn
    complex value functions for city planning decisions.
    """
    print("=" * 50)
    print("Training DQN Agent")
    print("=" * 50)
    
    # Create environment
    env = SimplifiedCityEnv(render_mode=None)
    
    # Initialize DQN agent
    model = DQN(
        "MultiInputPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=10000,
        batch_size=32,
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1000,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log=log_path,
        policy_kwargs=create_policy_kwargs()
    )
    
    # Create callbacks
    city_callback = CityBuilderCallback(verbose=1, log_freq=1000)
    
    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=[city_callback],
        progress_bar=True,
        log_interval=100
    )
    
    # Save final model
    Path(save_path).mkdir(parents=True, exist_ok=True)
    model.save(f"{save_path}/final_model")
    
    print(f"\nTraining complete! Model saved to {save_path}")
    
    return model


def train_a2c(
    env_id: str = "SimplifiedCity",
    total_timesteps: int = 400000,
    n_envs: int = 4,
    save_path: str = "./models/a2c_city_builder",
    log_path: str = "./logs/a2c"
) -> A2C:
    """
    Train an A2C agent on the city builder environment.
    
    A2C (Advantage Actor-Critic) is good for:
    - Fast training
    - Simpler than PPO but still effective
    - Good for environments with clear state-action values
    """
    print("=" * 50)
    print("Training A2C Agent")
    print("=" * 50)
    
    # Create vectorized environment
    env = make_vec_env(
        lambda: SimplifiedCityEnv(render_mode=None),
        n_envs=n_envs,
        vec_env_cls=DummyVecEnv
    )
    
    # Initialize A2C agent
    model = A2C(
        "MultiInputPolicy",
        env,
        learning_rate=7e-4,
        n_steps=5,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=log_path,
        policy_kwargs=create_policy_kwargs()
    )
    
    # Create callbacks
    city_callback = CityBuilderCallback(verbose=1, log_freq=1000)
    
    # Train the agent
    model.learn(
        total_timesteps=total_timesteps,
        callback=[city_callback],
        progress_bar=True
    )
    
    # Save final model
    Path(save_path).mkdir(parents=True, exist_ok=True)
    model.save(f"{save_path}/final_model")
    
    print(f"\nTraining complete! Model saved to {save_path}")
    
    return model


def evaluate_model(
    model,
    env: gym.Env,
    n_episodes: int = 10,
    render: bool = True
) -> Dict[str, Any]:
    """Evaluate a trained model"""
    
    episode_rewards = []
    episode_populations = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            if render and episode == 0:  # Render first episode
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_populations.append(info.get('population', 0))
        episode_lengths.append(episode_length)
        
        print(f"Episode {episode + 1}/{n_episodes}: "
              f"Reward={episode_reward:.2f}, "
              f"Population={info.get('population', 0)}, "
              f"Length={episode_length}")
    
    results = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_population': np.mean(episode_populations),
        'mean_length': np.mean(episode_lengths)
    }
    
    print("\n" + "=" * 50)
    print("Evaluation Results:")
    print(f"Mean Reward: {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
    print(f"Mean Population: {results['mean_population']:.0f}")
    print(f"Mean Episode Length: {results['mean_length']:.0f}")
    print("=" * 50)
    
    return results


def compare_algorithms():
    """Compare different RL algorithms on the city builder task"""
    
    algorithms = {
        'PPO': train_ppo,
        'A2C': train_a2c,
        'DQN': train_dqn
    }
    
    results = {}
    
    for name, train_fn in algorithms.items():
        print(f"\n{'=' * 60}")
        print(f"Training {name}")
        print(f"{'=' * 60}\n")
        
        model = train_fn(total_timesteps=100000)  # Shorter for comparison
        
        # Evaluate
        env = SimplifiedCityEnv(render_mode=None)
        eval_results = evaluate_model(model, env, n_episodes=20, render=False)
        results[name] = eval_results
        
        env.close()
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    algorithms = list(results.keys())
    rewards = [results[alg]['mean_reward'] for alg in algorithms]
    populations = [results[alg]['mean_population'] for alg in algorithms]
    
    axes[0].bar(algorithms, rewards)
    axes[0].set_ylabel('Mean Reward')
    axes[0].set_title('Algorithm Comparison: Rewards')
    axes[0].grid(axis='y', alpha=0.3)
    
    axes[1].bar(algorithms, populations)
    axes[1].set_ylabel('Mean Population')
    axes[1].set_title('Algorithm Comparison: Population')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('algorithm_comparison.png', dpi=150)
    print("\nComparison plot saved to algorithm_comparison.png")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train RL agents for city building")
    parser.add_argument(
        '--algorithm',
        type=str,
        choices=['ppo', 'dqn', 'a2c', 'compare'],
        default='ppo',
        help='RL algorithm to use'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=500000,
        help='Total timesteps for training'
    )
    parser.add_argument(
        '--eval',
        type=str,
        default=None,
        help='Path to model for evaluation'
    )
    parser.add_argument(
        '--record-trajectories',
        action='store_true',
        help='Record trajectories during training'
    )
    parser.add_argument(
        '--record-freq',
        type=int,
        default=10,
        help='Record every N episodes (default: 10)'
    )
    parser.add_argument(
        '--record-best-only',
        action='store_true',
        help='Only record top 10 best episodes'
    )

    args = parser.parse_args()
    
    if args.eval:
        # Evaluation mode
        env = SimplifiedCityEnv(render_mode="human")
        
        if 'ppo' in args.eval.lower():
            model = PPO.load(args.eval)
        elif 'dqn' in args.eval.lower():
            model = DQN.load(args.eval)
        elif 'a2c' in args.eval.lower():
            model = A2C.load(args.eval)
        else:
            raise ValueError("Cannot determine algorithm from path")
        
        evaluate_model(model, env, n_episodes=5, render=True)
        env.close()
        
    elif args.algorithm == 'compare':
        # Compare all algorithms
        compare_algorithms()
        
    else:
        # Training mode
        if args.algorithm == 'ppo':
            model = train_ppo(
                total_timesteps=args.timesteps,
                record_trajectories=args.record_trajectories,
                record_freq=args.record_freq,
                record_best_only=args.record_best_only
            )
        elif args.algorithm == 'dqn':
            model = train_dqn(total_timesteps=args.timesteps)
        elif args.algorithm == 'a2c':
            model = train_a2c(total_timesteps=args.timesteps)
        
        # Quick evaluation
        env = SimplifiedCityEnv(render_mode="human")
        evaluate_model(model, env, n_episodes=3, render=True)
        env.close()
