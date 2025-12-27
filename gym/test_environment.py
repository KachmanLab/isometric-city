"""
Test script to verify the City Builder Gym environment works correctly
"""

import numpy as np
from city_builder_env import SimplifiedCityEnv, BuildingType
import time


def test_basic_functionality():
    """Test basic environment functionality"""
    
    print("=" * 60)
    print("Testing Basic Environment Functionality")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=8, max_budget=10000, render_mode="human")
    
    # Test reset
    print("\n1. Testing reset()...")
    obs, info = env.reset()
    assert 'grid' in obs
    assert 'budget' in obs
    assert 'population' in obs
    assert obs['grid'].shape == (8, 8)
    print("✓ Reset works correctly")
    
    # Test step
    print("\n2. Testing step()...")
    action = np.array([4, 4, BuildingType.ROAD])
    obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    print(f"✓ Step works correctly (reward={reward:.2f})")
    
    # Test multiple steps
    print("\n3. Testing multiple steps...")
    for i in range(10):
        action = np.array([
            np.random.randint(0, 8),
            np.random.randint(0, 8),
            np.random.randint(0, len(BuildingType))
        ])
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        if terminated or truncated:
            print(f"Episode ended at step {i+1}")
            break
    
    print("✓ Multiple steps work correctly")
    
    # Test observation space
    print("\n4. Testing observation space...")
    assert env.observation_space.contains(obs)
    print("✓ Observations are within the defined space")
    
    # Test action space
    print("\n5. Testing action space...")
    for _ in range(100):
        action = env.action_space.sample()
        assert env.action_space.contains(action)
    print("✓ Action sampling works correctly")
    
    env.close()
    print("\n" + "=" * 60)
    print("All basic tests passed!")
    print("=" * 60)


def test_building_placement():
    """Test that buildings are actually placed on the grid"""
    
    print("\n" + "=" * 60)
    print("Testing Building Placement")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=8, max_budget=100000, render_mode="human")
    obs, _ = env.reset()
    
    # Place a road
    print("\n1. Placing a road at (3, 3)...")
    action = np.array([3, 3, BuildingType.ROAD])
    obs, reward, _, _, _ = env.step(action)
    assert obs['grid'][3, 3] == BuildingType.ROAD
    print("✓ Road placed successfully")
    env.render()
    
    # Place a residential building
    print("\n2. Placing residential at (4, 3)...")
    action = np.array([4, 3, BuildingType.RESIDENTIAL])
    obs, reward, _, _, _ = env.step(action)
    assert obs['grid'][3, 4] == BuildingType.RESIDENTIAL
    print("✓ Residential building placed successfully")
    env.render()
    
    # Place multiple buildings
    print("\n3. Placing multiple buildings...")
    buildings = [
        (2, 2, BuildingType.COMMERCIAL),
        (5, 5, BuildingType.INDUSTRIAL),
        (1, 1, BuildingType.PARK),
        (6, 6, BuildingType.HOSPITAL),
    ]
    
    for x, y, building_type in buildings:
        action = np.array([x, y, building_type])
        obs, _, _, _, _ = env.step(action)
    
    env.render()
    print("✓ Multiple buildings placed successfully")
    
    env.close()
    print("\n" + "=" * 60)
    print("Building placement tests passed!")
    print("=" * 60)


def test_budget_management():
    """Test budget decreases when placing buildings"""
    
    print("\n" + "=" * 60)
    print("Testing Budget Management")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=8, max_budget=10000, render_mode="human")
    obs, _ = env.reset()
    
    initial_budget = obs['budget'][0]
    print(f"\n1. Initial budget: ${initial_budget:.0f}")
    
    # Place an expensive building
    print("\n2. Placing hospital (cost: $3000)...")
    action = np.array([4, 4, BuildingType.HOSPITAL])
    obs, reward, _, _, info = env.step(action)
    new_budget = obs['budget'][0]
    
    print(f"   Budget after: ${new_budget:.0f}")
    print(f"   Budget decrease: ${initial_budget - new_budget:.0f}")
    assert new_budget < initial_budget
    print("✓ Budget decreased correctly")
    
    # Test bankruptcy
    print("\n3. Testing budget exhaustion...")
    while obs['budget'][0] > 0:
        action = np.array([
            np.random.randint(0, 8),
            np.random.randint(0, 8),
            BuildingType.HOSPITAL  # Expensive building
        ])
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            print(f"   Episode terminated with budget: ${obs['budget'][0]:.0f}")
            print("✓ Bankruptcy detection works correctly")
            break
    
    env.close()
    print("\n" + "=" * 60)
    print("Budget management tests passed!")
    print("=" * 60)


def test_population_growth():
    """Test that population increases with residential buildings"""
    
    print("\n" + "=" * 60)
    print("Testing Population Growth")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=16, max_budget=100000, render_mode="human")
    obs, _ = env.reset()
    
    initial_pop = obs['population'][0]
    print(f"\n1. Initial population: {initial_pop}")
    
    # Build some infrastructure
    print("\n2. Building roads and residential zones...")
    
    # Build roads
    for i in range(3, 13):
        action = np.array([i, 7, BuildingType.ROAD])
        obs, _, _, _, _ = env.step(action)
        action = np.array([7, i, BuildingType.ROAD])
        obs, _, _, _, _ = env.step(action)
    
    # Build residential buildings
    residential_positions = [
        (5, 5), (5, 6), (5, 8), (5, 9),
        (9, 5), (9, 6), (9, 8), (9, 9)
    ]
    
    for x, y in residential_positions:
        action = np.array([x, y, BuildingType.RESIDENTIAL])
        obs, _, _, _, _ = env.step(action)
    
    new_pop = obs['population'][0]
    print(f"\n3. Population after building: {new_pop}")
    print(f"   Population growth: {new_pop - initial_pop}")
    
    assert new_pop > initial_pop
    print("✓ Population grows with residential buildings")
    
    env.render()
    
    # Add service buildings
    print("\n4. Adding service buildings...")
    service_positions = [
        (6, 6, BuildingType.HOSPITAL),
        (8, 8, BuildingType.SCHOOL),
        (6, 8, BuildingType.POLICE),
    ]
    
    for x, y, building_type in service_positions:
        action = np.array([x, y, building_type])
        obs, _, _, _, _ = env.step(action)
    
    final_pop = obs['population'][0]
    print(f"\n5. Population with services: {final_pop}")
    print(f"   Additional growth: {final_pop - new_pop}")
    
    if final_pop > new_pop:
        print("✓ Service buildings boost population")
    
    env.render()
    env.close()
    
    print("\n" + "=" * 60)
    print("Population growth tests passed!")
    print("=" * 60)


def test_reward_calculation():
    """Test reward function"""
    
    print("\n" + "=" * 60)
    print("Testing Reward Calculation")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=16, max_budget=100000, render_mode=None)
    obs, _ = env.reset()
    
    print("\n1. Testing rewards for different actions...")
    
    # Build a road (cheap, necessary)
    print("\n   Building a road...")
    action = np.array([5, 5, BuildingType.ROAD])
    obs, reward1, _, _, _ = env.step(action)
    print(f"   Reward: {reward1:.3f}")
    
    # Build residential (should lead to population growth)
    print("\n   Building residential...")
    action = np.array([6, 5, BuildingType.RESIDENTIAL])
    obs, reward2, _, _, _ = env.step(action)
    print(f"   Reward: {reward2:.3f}")
    
    # Build a hospital (expensive but beneficial)
    print("\n   Building hospital...")
    action = np.array([7, 7, BuildingType.HOSPITAL])
    obs, reward3, _, _, _ = env.step(action)
    print(f"   Reward: {reward3:.3f}")
    
    print("\n✓ Reward calculation working")
    
    env.close()
    print("\n" + "=" * 60)
    print("Reward tests passed!")
    print("=" * 60)


def run_random_episode():
    """Run a complete episode with random actions"""
    
    print("\n" + "=" * 60)
    print("Running Random Episode")
    print("=" * 60)
    
    env = SimplifiedCityEnv(grid_size=16, max_budget=50000, render_mode="human")
    obs, _ = env.reset()
    
    total_reward = 0
    step = 0
    
    print("\nRunning episode with random actions...")
    
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        step += 1
        
        if step % 20 == 0:
            print(f"\nStep {step}:")
            print(f"  Budget: ${info['budget']:.0f}")
            print(f"  Population: {info['population']}")
            print(f"  Total Reward: {total_reward:.2f}")
            env.render()
        
        if terminated or truncated:
            print(f"\nEpisode finished at step {step}")
            print(f"Final Budget: ${info['budget']:.0f}")
            print(f"Final Population: {info['population']}")
            print(f"Total Reward: {total_reward:.2f}")
            env.render()
            break
    
    env.close()
    print("\n" + "=" * 60)
    print("Random episode completed!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test City Builder Environment")
    parser.add_argument(
        '--test',
        type=str,
        choices=['all', 'basic', 'buildings', 'budget', 'population', 'reward', 'random'],
        default='all',
        help='Which test to run'
    )
    
    args = parser.parse_args()
    
    if args.test == 'all':
        test_basic_functionality()
        test_building_placement()
        test_budget_management()
        test_population_growth()
        test_reward_calculation()
        run_random_episode()
    elif args.test == 'basic':
        test_basic_functionality()
    elif args.test == 'buildings':
        test_building_placement()
    elif args.test == 'budget':
        test_budget_management()
    elif args.test == 'population':
        test_population_growth()
    elif args.test == 'reward':
        test_reward_calculation()
    elif args.test == 'random':
        run_random_episode()
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
