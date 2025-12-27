"""
Alternative Training Approaches for City Builder
Beyond standard RL: Imitation Learning, Evolution Strategies, Behavior Cloning
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from copy import deepcopy
import random

from city_builder_env import SimplifiedCityEnv, BuildingType
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


@dataclass
class Trajectory:
    """Stores a trajectory of states, actions, rewards"""
    observations: List[Dict]
    actions: List[np.ndarray]
    rewards: List[float]
    total_reward: float
    
    def __len__(self):
        return len(self.actions)


class ExpertPolicy:
    """
    Hand-crafted expert policy for city building.
    Uses heuristics to demonstrate good city planning.
    """
    
    def __init__(self, grid_size: int = 16):
        self.grid_size = grid_size
        self.step_count = 0
        
    def get_action(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        """Generate action based on expert heuristics"""
        grid = observation['grid']
        budget = observation['budget'][0]
        population = observation['population'][0]
        
        self.step_count += 1
        
        # Phase 1: Build initial road network (steps 0-20)
        if self.step_count < 20:
            return self._build_road_network(grid)
        
        # Phase 2: Add residential zones (steps 20-40)
        elif self.step_count < 40:
            return self._build_residential(grid, budget)
        
        # Phase 3: Add commercial and industrial (steps 40-60)
        elif self.step_count < 60:
            return self._build_commercial_industrial(grid, budget)
        
        # Phase 4: Add services (steps 60-100)
        elif self.step_count < 100:
            return self._build_services(grid, budget, population)
        
        # Phase 5: Expand and optimize
        else:
            return self._expand_city(grid, budget, population)
    
    def _build_road_network(self, grid: np.ndarray) -> np.ndarray:
        """Build a grid road network"""
        # Create main roads every 4 tiles
        for i in range(0, self.grid_size, 4):
            if np.sum(grid[i, :] == BuildingType.ROAD) < self.grid_size // 2:
                x = i
                y = np.random.randint(0, self.grid_size)
                return np.array([x, y, BuildingType.ROAD])
            if np.sum(grid[:, i] == BuildingType.ROAD) < self.grid_size // 2:
                x = np.random.randint(0, self.grid_size)
                y = i
                return np.array([x, y, BuildingType.ROAD])
        
        return self._random_road(grid)
    
    def _build_residential(self, grid: np.ndarray, budget: float) -> np.ndarray:
        """Build residential zones near roads"""
        if budget < 500:
            return self._random_road(grid)
        
        # Find empty spots adjacent to roads
        road_positions = np.argwhere(grid == BuildingType.ROAD)
        if len(road_positions) == 0:
            return self._random_road(grid)
        
        for _ in range(20):
            road_pos = road_positions[np.random.randint(len(road_positions))]
            # Check adjacent positions
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                x, y = road_pos[0] + dx, road_pos[1] + dy
                if (0 <= x < self.grid_size and 0 <= y < self.grid_size 
                    and grid[y, x] == BuildingType.EMPTY):
                    return np.array([x, y, BuildingType.RESIDENTIAL])
        
        return np.array([np.random.randint(self.grid_size), 
                        np.random.randint(self.grid_size), 
                        BuildingType.RESIDENTIAL])
    
    def _build_commercial_industrial(self, grid: np.ndarray, budget: float) -> np.ndarray:
        """Build commercial and industrial zones"""
        if budget < 800:
            return self._build_residential(grid, budget)
        
        # Alternate between commercial and industrial
        building_type = (BuildingType.COMMERCIAL if np.random.random() > 0.5 
                        else BuildingType.INDUSTRIAL)
        
        # Find spots near roads
        road_positions = np.argwhere(grid == BuildingType.ROAD)
        if len(road_positions) > 0:
            road_pos = road_positions[np.random.randint(len(road_positions))]
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                x, y = road_pos[0] + dx, road_pos[1] + dy
                if (0 <= x < self.grid_size and 0 <= y < self.grid_size 
                    and grid[y, x] == BuildingType.EMPTY):
                    return np.array([x, y, building_type])
        
        return np.array([np.random.randint(self.grid_size), 
                        np.random.randint(self.grid_size), 
                        building_type])
    
    def _build_services(self, grid: np.ndarray, budget: float, population: int) -> np.ndarray:
        """Build service buildings strategically"""
        # Determine which service is most needed
        has_police = np.any(grid == BuildingType.POLICE)
        has_fire = np.any(grid == BuildingType.FIRE_STATION)
        has_hospital = np.any(grid == BuildingType.HOSPITAL)
        has_school = np.any(grid == BuildingType.SCHOOL)
        
        if not has_police and budget >= 2000:
            building_type = BuildingType.POLICE
        elif not has_fire and budget >= 2500:
            building_type = BuildingType.FIRE_STATION
        elif not has_hospital and budget >= 3000:
            building_type = BuildingType.HOSPITAL
        elif not has_school and budget >= 2000:
            building_type = BuildingType.SCHOOL
        else:
            # Add parks for happiness
            if budget >= 300:
                building_type = BuildingType.PARK
            else:
                return self._build_residential(grid, budget)
        
        # Place in central location
        center_x, center_y = self.grid_size // 2, self.grid_size // 2
        for radius in range(5):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    x, y = center_x + dx, center_y + dy
                    if (0 <= x < self.grid_size and 0 <= y < self.grid_size 
                        and grid[y, x] == BuildingType.EMPTY):
                        return np.array([x, y, building_type])
        
        return np.array([np.random.randint(self.grid_size), 
                        np.random.randint(self.grid_size), 
                        building_type])
    
    def _expand_city(self, grid: np.ndarray, budget: float, population: int) -> np.ndarray:
        """Continue expanding the city intelligently"""
        # Balance different building types based on current state
        residential_count = np.sum(grid == BuildingType.RESIDENTIAL)
        commercial_count = np.sum(grid == BuildingType.COMMERCIAL)
        industrial_count = np.sum(grid == BuildingType.INDUSTRIAL)
        
        if residential_count < commercial_count + industrial_count:
            return self._build_residential(grid, budget)
        elif commercial_count < industrial_count:
            return self._build_commercial_industrial(grid, budget)
        else:
            return self._build_services(grid, budget, population)
    
    def _random_road(self, grid: np.ndarray) -> np.ndarray:
        """Place a random road"""
        x, y = np.random.randint(self.grid_size), np.random.randint(self.grid_size)
        return np.array([x, y, BuildingType.ROAD])
    
    def reset(self):
        """Reset the policy state"""
        self.step_count = 0


def collect_expert_trajectories(
    n_trajectories: int = 50,
    render: bool = False
) -> List[Trajectory]:
    """Collect trajectories from expert policy"""
    
    print(f"Collecting {n_trajectories} expert trajectories...")
    
    env = SimplifiedCityEnv(render_mode="human" if render else None)
    expert = ExpertPolicy(grid_size=16)
    trajectories = []
    
    for i in range(n_trajectories):
        observations = []
        actions = []
        rewards = []
        
        obs, info = env.reset()
        expert.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = expert.get_action(obs)
            
            observations.append(obs)
            actions.append(action)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            rewards.append(reward)
            total_reward += reward
            
            if render:
                env.render()
        
        trajectory = Trajectory(
            observations=observations,
            actions=actions,
            rewards=rewards,
            total_reward=total_reward
        )
        trajectories.append(trajectory)
        
        print(f"Trajectory {i+1}/{n_trajectories}: "
              f"Reward={total_reward:.2f}, "
              f"Population={info['population']}, "
              f"Steps={len(trajectory)}")
    
    env.close()
    return trajectories


class BehaviorCloningPolicy(nn.Module):
    """Neural network for behavior cloning"""
    
    def __init__(self, grid_size: int, num_building_types: int):
        super().__init__()
        
        self.grid_size = grid_size
        
        # CNN for processing grid
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)
        )
        
        # Calculate CNN output size
        cnn_output_size = 64 * 4 * 4
        
        # MLP for combining features
        self.fc = nn.Sequential(
            nn.Linear(cnn_output_size + 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Output heads for each action component
        self.x_head = nn.Linear(128, grid_size)
        self.y_head = nn.Linear(128, grid_size)
        self.building_head = nn.Linear(128, num_building_types)
    
    def forward(self, grid, budget, population):
        # Process grid
        batch_size = grid.shape[0]
        grid_features = self.cnn(grid.unsqueeze(1).float())
        grid_features = grid_features.view(batch_size, -1)
        
        # Combine with other features
        other_features = torch.cat([budget, population], dim=1)
        combined = torch.cat([grid_features, other_features], dim=1)
        
        # Get action predictions
        features = self.fc(combined)
        x_logits = self.x_head(features)
        y_logits = self.y_head(features)
        building_logits = self.building_head(features)
        
        return x_logits, y_logits, building_logits


def train_behavior_cloning(
    trajectories: List[Trajectory],
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3
) -> BehaviorCloningPolicy:
    """Train policy using behavior cloning from expert trajectories"""
    
    print("\nTraining Behavior Cloning Policy...")
    
    # Prepare dataset
    all_observations = []
    all_actions = []
    
    for traj in trajectories:
        all_observations.extend(traj.observations)
        all_actions.extend(traj.actions)
    
    # Create model
    policy = BehaviorCloningPolicy(grid_size=16, num_building_types=len(BuildingType))
    optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    for epoch in range(epochs):
        total_loss = 0
        num_batches = len(all_observations) // batch_size
        
        indices = np.random.permutation(len(all_observations))
        
        for i in range(num_batches):
            batch_indices = indices[i * batch_size:(i + 1) * batch_size]
            
            # Prepare batch
            batch_grids = torch.stack([
                torch.tensor(all_observations[idx]['grid']) 
                for idx in batch_indices
            ])
            batch_budgets = torch.stack([
                torch.tensor(all_observations[idx]['budget']) 
                for idx in batch_indices
            ])
            batch_populations = torch.stack([
                torch.tensor(all_observations[idx]['population']) 
                for idx in batch_indices
            ])
            batch_actions = torch.stack([
                torch.tensor(all_actions[idx]) 
                for idx in batch_indices
            ])
            
            # Forward pass
            x_logits, y_logits, building_logits = policy(
                batch_grids, batch_budgets, batch_populations
            )
            
            # Calculate loss
            x_loss = criterion(x_logits, batch_actions[:, 0].long())
            y_loss = criterion(y_logits, batch_actions[:, 1].long())
            building_loss = criterion(building_logits, batch_actions[:, 2].long())
            
            loss = x_loss + y_loss + building_loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    return policy


class EvolutionStrategy:
    """
    Simple Evolution Strategy for city building.
    Evolves a population of policies without computing gradients.
    """
    
    def __init__(
        self,
        policy_size: int = 1000,
        population_size: int = 50,
        sigma: float = 0.1,
        learning_rate: float = 0.03
    ):
        self.policy_size = policy_size
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        
        # Initialize policy parameters
        self.theta = np.random.randn(policy_size) * 0.1
    
    def get_action(self, observation: Dict, theta: np.ndarray) -> np.ndarray:
        """Compute action from policy parameters and observation"""
        # Simple linear policy
        grid_flat = observation['grid'].flatten()
        budget = observation['budget'][0]
        population = observation['population'][0]
        
        # Truncate or pad theta to match input size
        input_size = len(grid_flat) + 2
        if len(theta) < input_size:
            theta = np.pad(theta, (0, input_size - len(theta)))
        
        features = np.concatenate([grid_flat, [budget / 100000, population / 10000]])
        
        # Compute action logits
        logits = features[:len(theta)] @ theta
        
        # Sample action
        grid_size = observation['grid'].shape[0]
        x = np.random.randint(0, grid_size)
        y = np.random.randint(0, grid_size)
        building_type = int(np.abs(logits) % len(BuildingType))
        
        return np.array([x, y, building_type])
    
    def evaluate_policy(self, theta: np.ndarray, n_episodes: int = 3) -> float:
        """Evaluate a policy"""
        env = SimplifiedCityEnv(render_mode=None)
        total_reward = 0
        
        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            while not done:
                action = self.get_action(obs, theta)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
        
        env.close()
        return total_reward / n_episodes
    
    def train(self, generations: int = 100) -> np.ndarray:
        """Train using evolution strategy"""
        
        print("\nTraining Evolution Strategy...")
        
        for generation in range(generations):
            # Generate population
            noise = np.random.randn(self.population_size, self.policy_size)
            population = [self.theta + self.sigma * n for n in noise]
            
            # Evaluate population
            rewards = [self.evaluate_policy(theta) for theta in population]
            
            # Update policy
            weighted_noise = sum(r * n for r, n in zip(rewards, noise))
            self.theta += self.learning_rate / (self.population_size * self.sigma) * weighted_noise
            
            # Log progress
            print(f"Generation {generation+1}/{generations}, "
                  f"Best Reward: {max(rewards):.2f}, "
                  f"Mean Reward: {np.mean(rewards):.2f}")
        
        return self.theta


def demonstrate_imitation_learning():
    """Full pipeline: collect expert data → train BC → evaluate"""
    
    print("=" * 60)
    print("IMITATION LEARNING DEMONSTRATION")
    print("=" * 60)
    
    # Step 1: Collect expert trajectories
    trajectories = collect_expert_trajectories(n_trajectories=30, render=False)
    
    # Step 2: Train behavior cloning policy
    bc_policy = train_behavior_cloning(trajectories, epochs=50)
    
    # Step 3: Evaluate learned policy
    print("\nEvaluating Behavior Cloning Policy...")
    env = SimplifiedCityEnv(render_mode="human")
    
    for episode in range(3):
        obs, info = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # Convert observation to tensors
            grid = torch.tensor(obs['grid']).unsqueeze(0)
            budget = torch.tensor(obs['budget']).unsqueeze(0)
            population = torch.tensor(obs['population']).unsqueeze(0)
            
            # Get action from policy
            with torch.no_grad():
                x_logits, y_logits, building_logits = bc_policy(grid, budget, population)
                x = torch.argmax(x_logits, dim=1).item()
                y = torch.argmax(y_logits, dim=1).item()
                building_type = torch.argmax(building_logits, dim=1).item()
            
            action = np.array([x, y, building_type])
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            
            env.render()
        
        print(f"\nEpisode {episode + 1}: Reward={total_reward:.2f}, "
              f"Population={info['population']}")
    
    env.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, choices=['imitation', 'evolution', 'expert'],
                       default='imitation')
    args = parser.parse_args()
    
    if args.method == 'imitation':
        demonstrate_imitation_learning()
    
    elif args.method == 'evolution':
        es = EvolutionStrategy(population_size=20)
        best_theta = es.train(generations=50)
        
        # Evaluate best policy
        print("\nEvaluating best policy...")
        env = SimplifiedCityEnv(render_mode="human")
        for _ in range(3):
            obs, _ = env.reset()
            done = False
            while not done:
                action = es.get_action(obs, best_theta)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                env.render()
        env.close()
    
    elif args.method == 'expert':
        # Just demonstrate expert policy
        env = SimplifiedCityEnv(render_mode="human")
        expert = ExpertPolicy()
        
        for _ in range(3):
            obs, _ = env.reset()
            expert.reset()
            done = False
            
            while not done:
                action = expert.get_action(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                env.render()
        
        env.close()
