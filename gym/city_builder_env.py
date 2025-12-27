"""
Gymnasium Environment for Isometric City Builder
Wraps the isometric-city game for RL agent training
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Optional, Any
import subprocess
import requests
import json
import time
from dataclasses import dataclass
from enum import IntEnum


class BuildingType(IntEnum):
    """Building types available in the city builder"""
    EMPTY = 0
    ROAD = 1
    RESIDENTIAL = 2
    COMMERCIAL = 3
    INDUSTRIAL = 4
    PARK = 5
    POLICE = 6
    FIRE_STATION = 7
    HOSPITAL = 8
    SCHOOL = 9
    POWER_PLANT = 10
    WATER_TOWER = 11
    TREE = 12
    RAIL = 13
    PARK_LARGE = 14


class ActionType(IntEnum):
    """Action types the agent can take"""
    BUILD = 0
    DEMOLISH = 1
    ZONE = 2
    NO_OP = 3


@dataclass
class CityMetrics:
    """Metrics tracked from the city simulation"""
    population: int = 0
    happiness: float = 0.0
    budget: float = 0.0
    employment_rate: float = 0.0
    traffic_flow: float = 0.0
    crime_rate: float = 0.0
    fire_risk: float = 0.0
    health_index: float = 0.0
    education_index: float = 0.0
    pollution: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'population': float(self.population),
            'happiness': self.happiness,
            'budget': self.budget,
            'employment_rate': self.employment_rate,
            'traffic_flow': self.traffic_flow,
            'crime_rate': self.crime_rate,
            'fire_risk': self.fire_risk,
            'health_index': self.health_index,
            'education_index': self.education_index,
            'pollution': self.pollution
        }


class IsometricCityEnv(gym.Env):
    """
    Gymnasium environment for training RL agents on city building.
    
    Observation Space:
        - Grid of building types (grid_size x grid_size)
        - City metrics vector (10 values)
        - Budget information
        
    Action Space:
        MultiDiscrete: [action_type, x_coord, y_coord, building_type]
        
    Reward:
        Weighted combination of:
        - Population growth
        - Happiness increase
        - Budget management
        - Service coverage (police, fire, health, education)
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        grid_size: int = 32,
        max_budget: float = 1000000.0,
        server_url: str = "http://localhost:3000",
        render_mode: Optional[str] = None,
        max_steps: int = 1000,
        reward_weights: Optional[Dict[str, float]] = None
    ):
        super().__init__()
        
        self.grid_size = grid_size
        self.max_budget = max_budget
        self.server_url = server_url
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.current_step = 0
        
        # Reward weights for different objectives
        self.reward_weights = reward_weights or {
            'population': 0.3,
            'happiness': 0.25,
            'budget': 0.15,
            'services': 0.2,
            'sustainability': 0.1
        }
        
        # Define action space
        # [action_type, x_coord, y_coord, building_type]
        self.action_space = spaces.MultiDiscrete([
            len(ActionType),      # Action type
            grid_size,            # X coordinate
            grid_size,            # Y coordinate
            len(BuildingType)     # Building type
        ])
        
        # Define observation space
        self.observation_space = spaces.Dict({
            # Grid of building types
            'grid': spaces.Box(
                low=0,
                high=len(BuildingType) - 1,
                shape=(grid_size, grid_size),
                dtype=np.int32
            ),
            # City metrics
            'metrics': spaces.Box(
                low=np.array([0, 0, -1e6, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
                high=np.array([1e6, 100, 1e6, 100, 100, 100, 100, 100, 100, 100], dtype=np.float32),
                dtype=np.float32
            ),
            # Budget remaining
            'budget': spaces.Box(
                low=0,
                high=max_budget,
                shape=(1,),
                dtype=np.float32
            )
        })
        
        # Initialize state
        self.grid = np.zeros((grid_size, grid_size), dtype=np.int32)
        self.metrics = CityMetrics(budget=max_budget)
        self.previous_metrics = CityMetrics(budget=max_budget)
        
        # Game server process
        self.server_process = None
        
    def _start_server(self) -> None:
        """Start the Next.js development server"""
        try:
            # Check if server is already running
            response = requests.get(f"{self.server_url}/api/health", timeout=1)
            if response.status_code == 200:
                print("Server already running")
                return
        except requests.exceptions.RequestException:
            pass
        
        print("Starting city builder server...")
        self.server_process = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd="./isometric-city",  # Assumes repo is cloned here
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait for server to be ready
        max_retries = 30
        for i in range(max_retries):
            try:
                response = requests.get(f"{self.server_url}/api/health", timeout=1)
                if response.status_code == 200:
                    print("Server ready!")
                    return
            except requests.exceptions.RequestException:
                time.sleep(1)
        
        raise RuntimeError("Failed to start server")
    
    def _stop_server(self) -> None:
        """Stop the game server"""
        if self.server_process:
            self.server_process.terminate()
            self.server_process.wait()
    
    def _get_state_from_server(self) -> Dict[str, Any]:
        """Fetch current game state from server"""
        try:
            response = requests.get(f"{self.server_url}/api/state")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching state: {e}")
            return {}
    
    def _send_action_to_server(self, action_data: Dict[str, Any]) -> bool:
        """Send action to server and return success status"""
        try:
            response = requests.post(
                f"{self.server_url}/api/action",
                json=action_data,
                timeout=5
            )
            response.raise_for_status()
            return response.json().get('success', False)
        except requests.exceptions.RequestException as e:
            print(f"Error sending action: {e}")
            return False
    
    def _parse_state(self, state_data: Dict[str, Any]) -> None:
        """Parse state data from server into internal representation"""
        if not state_data:
            return
        
        # Update grid
        if 'grid' in state_data:
            grid_data = state_data['grid']
            for y, row in enumerate(grid_data):
                for x, cell in enumerate(row):
                    if x < self.grid_size and y < self.grid_size:
                        self.grid[y, x] = cell.get('type', 0)
        
        # Update metrics
        if 'metrics' in state_data:
            m = state_data['metrics']
            self.metrics = CityMetrics(
                population=m.get('population', 0),
                happiness=m.get('happiness', 0.0),
                budget=m.get('budget', 0.0),
                employment_rate=m.get('employment_rate', 0.0),
                traffic_flow=m.get('traffic_flow', 0.0),
                crime_rate=m.get('crime_rate', 0.0),
                fire_risk=m.get('fire_risk', 0.0),
                health_index=m.get('health_index', 0.0),
                education_index=m.get('education_index', 0.0),
                pollution=m.get('pollution', 0.0)
            )
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Get current observation"""
        metrics_array = np.array([
            self.metrics.population,
            self.metrics.happiness,
            self.metrics.budget,
            self.metrics.employment_rate,
            self.metrics.traffic_flow,
            self.metrics.crime_rate,
            self.metrics.fire_risk,
            self.metrics.health_index,
            self.metrics.education_index,
            self.metrics.pollution
        ], dtype=np.float32)
        
        return {
            'grid': self.grid.copy(),
            'metrics': metrics_array,
            'budget': np.array([self.metrics.budget], dtype=np.float32)
        }
    
    def _calculate_reward(self) -> float:
        """Calculate reward based on city performance"""
        reward = 0.0
        
        # Population growth reward
        pop_growth = self.metrics.population - self.previous_metrics.population
        reward += self.reward_weights['population'] * (pop_growth / 100.0)
        
        # Happiness reward
        happiness_change = self.metrics.happiness - self.previous_metrics.happiness
        reward += self.reward_weights['happiness'] * (happiness_change / 10.0)
        
        # Budget management (penalize bankruptcy, reward surplus)
        if self.metrics.budget < 0:
            reward -= self.reward_weights['budget'] * 10.0
        else:
            budget_efficiency = min(self.metrics.budget / self.max_budget, 1.0)
            reward += self.reward_weights['budget'] * budget_efficiency
        
        # Service coverage reward
        service_score = (
            self.metrics.health_index +
            self.metrics.education_index +
            (100 - self.metrics.crime_rate) +
            (100 - self.metrics.fire_risk)
        ) / 400.0
        reward += self.reward_weights['services'] * service_score * 10.0
        
        # Sustainability (low pollution, good traffic)
        sustainability_score = (
            (100 - self.metrics.pollution) +
            self.metrics.traffic_flow
        ) / 200.0
        reward += self.reward_weights['sustainability'] * sustainability_score * 5.0
        
        # Penalty for unemployment
        if self.metrics.employment_rate < 50:
            reward -= 2.0
        
        return reward
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.metrics = CityMetrics(budget=self.max_budget)
        self.previous_metrics = CityMetrics(budget=self.max_budget)
        
        # Reset game state on server
        try:
            requests.post(f"{self.server_url}/api/reset")
        except requests.exceptions.RequestException:
            print("Warning: Could not reset server state")
        
        observation = self._get_observation()
        info = {'step': self.current_step, 'metrics': self.metrics.to_dict()}
        
        return observation, info
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment"""
        self.current_step += 1
        
        # Store previous metrics for reward calculation
        self.previous_metrics = CityMetrics(**self.metrics.to_dict())
        
        # Parse action
        action_type, x, y, building_type = action
        
        # Create action data
        action_data = {
            'type': int(action_type),
            'x': int(x),
            'y': int(y),
            'building_type': int(building_type)
        }
        
        # Send action to server
        success = self._send_action_to_server(action_data)
        
        # Get updated state
        state_data = self._get_state_from_server()
        self._parse_state(state_data)
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check termination conditions
        terminated = (
            self.metrics.budget < 0 or  # Bankruptcy
            self.metrics.happiness < 10 or  # Citizens too unhappy
            self.current_step >= self.max_steps
        )
        
        truncated = False
        
        observation = self._get_observation()
        info = {
            'step': self.current_step,
            'metrics': self.metrics.to_dict(),
            'action_success': success
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render the environment"""
        if self.render_mode == "human":
            print(f"\n=== Step {self.current_step} ===")
            print(f"Population: {self.metrics.population}")
            print(f"Happiness: {self.metrics.happiness:.1f}")
            print(f"Budget: ${self.metrics.budget:.0f}")
            print(f"Employment: {self.metrics.employment_rate:.1f}%")
        elif self.render_mode == "rgb_array":
            # Could return a screenshot from the server
            pass
    
    def close(self):
        """Clean up resources"""
        self._stop_server()


class SimplifiedCityEnv(gym.Env):
    """
    Simplified version for faster training without server dependency.
    Uses a simplified city simulation logic.
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 4}
    
    def __init__(
        self,
        grid_size: int = 16,
        max_budget: float = 100000.0,
        render_mode: Optional[str] = None,
        max_steps: int = 500
    ):
        super().__init__()
        
        self.grid_size = grid_size
        self.max_budget = max_budget
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.current_step = 0
        
        # Action space: [x, y, building_type]
        self.action_space = spaces.MultiDiscrete([
            grid_size,
            grid_size,
            len(BuildingType)
        ])
        
        # Observation space
        self.observation_space = spaces.Dict({
            'grid': spaces.Box(
                low=0,
                high=len(BuildingType) - 1,
                shape=(grid_size, grid_size),
                dtype=np.int32
            ),
            'budget': spaces.Box(
                low=0,
                high=max_budget,
                shape=(1,),
                dtype=np.float32
            ),
            'population': spaces.Box(
                low=0,
                high=100000,
                shape=(1,),
                dtype=np.int32
            )
        })
        
        # Building costs
        self.building_costs = {
            BuildingType.EMPTY: 10,           # Small cost to bulldoze
            BuildingType.ROAD: 100,
            BuildingType.RESIDENTIAL: 500,
            BuildingType.COMMERCIAL: 800,
            BuildingType.INDUSTRIAL: 1000,
            BuildingType.PARK: 300,
            BuildingType.POLICE: 2000,
            BuildingType.FIRE_STATION: 2500,
            BuildingType.HOSPITAL: 3000,
            BuildingType.SCHOOL: 2000,
            BuildingType.POWER_PLANT: 5000,
            BuildingType.WATER_TOWER: 1500,
            BuildingType.TREE: 50,
            BuildingType.RAIL: 150,
            BuildingType.PARK_LARGE: 1200
        }
        
        self.reset()
    
    def _calculate_population(self) -> int:
        """Calculate population based on residential zones and services"""
        residential_count = np.sum(self.grid == BuildingType.RESIDENTIAL)

        # Base population per residential
        base_pop = residential_count * 100

        # Bonuses for services
        has_police = np.any(self.grid == BuildingType.POLICE)
        has_fire = np.any(self.grid == BuildingType.FIRE_STATION)
        has_hospital = np.any(self.grid == BuildingType.HOSPITAL)
        has_school = np.any(self.grid == BuildingType.SCHOOL)
        has_power = np.any(self.grid == BuildingType.POWER_PLANT)
        has_water = np.any(self.grid == BuildingType.WATER_TOWER)

        # Parks and trees provide environment bonus
        park_count = np.sum(self.grid == BuildingType.PARK)
        large_park_count = np.sum(self.grid == BuildingType.PARK_LARGE)
        tree_count = np.sum(self.grid == BuildingType.TREE)
        environment_score = (park_count + large_park_count * 3 + tree_count * 0.5) / max(residential_count, 1)

        multiplier = 1.0
        if has_police:
            multiplier += 0.1
        if has_fire:
            multiplier += 0.1
        if has_hospital:
            multiplier += 0.15
        if has_school:
            multiplier += 0.15
        if has_power:
            multiplier += 0.2  # Power is important
        if has_water:
            multiplier += 0.15

        # Environment bonus (capped at 0.3)
        multiplier += min(environment_score, 0.3)

        return int(base_pop * multiplier)
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.budget = self.max_budget
        self.population = 0
        
        observation = {
            'grid': self.grid.copy(),
            'budget': np.array([self.budget], dtype=np.float32),
            'population': np.array([self.population], dtype=np.int32)
        }
        
        return observation, {}
    
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute action"""
        self.current_step += 1
        x, y, building_type = action
        
        old_population = self.population
        reward = 0.0
        
        # Check if valid position
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            cost = self.building_costs[BuildingType(building_type)]
            
            # Check budget
            if self.budget >= cost:
                # Place building
                self.grid[y, x] = building_type
                self.budget -= cost
                
                # Update population
                self.population = self._calculate_population()
                
                # Reward for population growth
                pop_change = self.population - old_population
                reward += pop_change / 100.0
                
                # Reward for building useful structures
                if building_type in [BuildingType.POLICE, BuildingType.FIRE_STATION,
                                    BuildingType.HOSPITAL, BuildingType.SCHOOL]:
                    reward += 5.0
                elif building_type in [BuildingType.POWER_PLANT, BuildingType.WATER_TOWER]:
                    reward += 8.0  # Utilities are very important
                elif building_type in [BuildingType.PARK, BuildingType.TREE]:
                    reward += 1.0  # Small reward for environment
                elif building_type == BuildingType.PARK_LARGE:
                    reward += 3.0
                elif building_type in [BuildingType.ROAD, BuildingType.RAIL]:
                    reward += 0.5  # Infrastructure is necessary
            else:
                # Penalty for invalid action
                reward -= 1.0
        
        # Small negative reward for each step to encourage efficiency
        reward -= 0.01
        
        # Terminal conditions
        terminated = self.budget <= 0 or self.current_step >= self.max_steps
        
        observation = {
            'grid': self.grid.copy(),
            'budget': np.array([self.budget], dtype=np.float32),
            'population': np.array([self.population], dtype=np.int32)
        }
        
        info = {
            'step': self.current_step,
            'budget': self.budget,
            'population': self.population
        }
        
        return observation, reward, terminated, False, info
    
    def render(self):
        """Render environment"""
        if self.render_mode == "human":
            print(f"\n=== Step {self.current_step} ===")
            print(f"Budget: ${self.budget:.0f}")
            print(f"Population: {self.population}")
            print("\nCity Grid:")
            symbols = {
                BuildingType.EMPTY: '.',
                BuildingType.ROAD: '═',
                BuildingType.RESIDENTIAL: 'R',
                BuildingType.COMMERCIAL: 'C',
                BuildingType.INDUSTRIAL: 'I',
                BuildingType.PARK: 'P',
                BuildingType.POLICE: '♦',
                BuildingType.FIRE_STATION: 'F',
                BuildingType.HOSPITAL: 'H',
                BuildingType.SCHOOL: 'S'
            }
            for row in self.grid:
                print(''.join(symbols.get(BuildingType(cell), '?') for cell in row))
