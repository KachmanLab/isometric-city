"""
Trajectory recording system for city builder RL training.
Records observations, actions, and rewards during training for later analysis.

Usage:
    from trajectory_recorder import TrajectoryRecorder

    recorder = TrajectoryRecorder("./trajectories")
    recorder.start_episode()
    recorder.record_step(obs, action, reward, info)
    recorder.end_episode()
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import pickle


class TrajectoryRecorder:
    """Records and saves trajectories during RL training."""

    def __init__(self, save_dir: str = "./trajectories", max_episodes: int = 100):
        """
        Initialize trajectory recorder.

        Args:
            save_dir: Directory to save trajectories
            max_episodes: Maximum number of episodes to keep (oldest are deleted)
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_episodes = max_episodes

        self.current_episode: Optional[Dict] = None
        self.episode_count = 0

    def start_episode(self, episode_num: Optional[int] = None):
        """Start recording a new episode."""
        if episode_num is None:
            episode_num = self.episode_count

        self.current_episode = {
            'episode_num': episode_num,
            'start_time': datetime.now().isoformat(),
            'steps': [],
            'total_reward': 0,
            'length': 0
        }

    def record_step(self, observation: Dict, action: Any, reward: float,
                   terminated: bool, truncated: bool, info: Dict):
        """
        Record a single step in the current episode.

        Args:
            observation: Environment observation
            action: Action taken
            reward: Reward received
            terminated: Episode terminated flag
            truncated: Episode truncated flag
            info: Additional information
        """
        if self.current_episode is None:
            raise ValueError("No episode started. Call start_episode() first.")

        step_data = {
            'step': len(self.current_episode['steps']),
            'observation': self._serialize_observation(observation),
            'action': self._serialize_action(action),
            'reward': float(reward),
            'terminated': terminated,
            'truncated': truncated,
            'info': self._serialize_info(info)
        }

        self.current_episode['steps'].append(step_data)
        self.current_episode['total_reward'] += reward
        self.current_episode['length'] += 1

    def end_episode(self, save: bool = True) -> Optional[str]:
        """
        End the current episode and optionally save it.

        Args:
            save: Whether to save the episode to disk

        Returns:
            Path to saved file if saved, None otherwise
        """
        if self.current_episode is None:
            return None

        self.current_episode['end_time'] = datetime.now().isoformat()

        if save:
            filepath = self._save_episode(self.current_episode)
            self._cleanup_old_episodes()
            self.episode_count += 1
            self.current_episode = None
            return str(filepath)

        self.current_episode = None
        return None

    def _save_episode(self, episode: Dict) -> Path:
        """Save episode to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        episode_num = episode['episode_num']
        filename = f"episode_{episode_num:06d}_{timestamp}.pkl"
        filepath = self.save_dir / filename

        with open(filepath, 'wb') as f:
            pickle.dump(episode, f)

        # Also save metadata as JSON for easy inspection
        metadata = {
            'episode_num': episode['episode_num'],
            'start_time': episode['start_time'],
            'end_time': episode['end_time'],
            'total_reward': episode['total_reward'],
            'length': episode['length']
        }

        json_path = filepath.with_suffix('.json')
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return filepath

    def _cleanup_old_episodes(self):
        """Remove oldest episodes if we exceed max_episodes."""
        episode_files = sorted(self.save_dir.glob("episode_*.pkl"))

        if len(episode_files) > self.max_episodes:
            files_to_remove = episode_files[:-self.max_episodes]
            for filepath in files_to_remove:
                filepath.unlink()
                json_path = filepath.with_suffix('.json')
                if json_path.exists():
                    json_path.unlink()

    def _serialize_observation(self, obs: Dict) -> Dict:
        """Serialize observation for storage."""
        serialized = {}
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    'type': 'ndarray',
                    'data': value.tolist(),
                    'dtype': str(value.dtype),
                    'shape': value.shape
                }
            else:
                serialized[key] = value
        return serialized

    def _serialize_action(self, action: Any) -> Any:
        """Serialize action for storage."""
        if isinstance(action, np.ndarray):
            return {
                'type': 'ndarray',
                'data': action.tolist(),
                'dtype': str(action.dtype),
                'shape': action.shape
            }
        return action

    def _serialize_info(self, info: Dict) -> Dict:
        """Serialize info dict for storage."""
        serialized = {}
        for key, value in info.items():
            if isinstance(value, np.ndarray):
                serialized[key] = value.tolist()
            elif isinstance(value, (int, float, str, bool, type(None))):
                serialized[key] = value
            else:
                serialized[key] = str(value)
        return serialized


class TrajectoryLoader:
    """Load and analyze saved trajectories."""

    def __init__(self, save_dir: str = "./trajectories"):
        """Initialize trajectory loader."""
        self.save_dir = Path(save_dir)

    def list_episodes(self) -> List[Dict]:
        """List all saved episodes with metadata."""
        episodes = []
        for json_path in sorted(self.save_dir.glob("episode_*.json")):
            with open(json_path, 'r') as f:
                metadata = json.load(f)
                metadata['filepath'] = str(json_path.with_suffix('.pkl'))
                episodes.append(metadata)
        return episodes

    def load_episode(self, filepath: str) -> Dict:
        """Load a specific episode."""
        with open(filepath, 'rb') as f:
            episode = pickle.load(f)
        return episode

    def get_best_episodes(self, n: int = 10) -> List[Dict]:
        """Get the n episodes with highest total reward."""
        episodes = self.list_episodes()
        sorted_episodes = sorted(episodes, key=lambda x: x['total_reward'], reverse=True)
        return sorted_episodes[:n]

    def get_recent_episodes(self, n: int = 10) -> List[Dict]:
        """Get the n most recent episodes."""
        episodes = self.list_episodes()
        return episodes[-n:]

    def export_for_visualization(self, episode_filepath: str, output_path: str):
        """
        Export episode in format suitable for web visualization.

        Args:
            episode_filepath: Path to episode pickle file
            output_path: Where to save the visualization-ready JSON
        """
        episode = self.load_episode(episode_filepath)

        viz_data = {
            'metadata': {
                'episode_num': episode['episode_num'],
                'total_reward': episode['total_reward'],
                'length': episode['length'],
                'start_time': episode['start_time'],
                'end_time': episode['end_time']
            },
            'steps': []
        }

        for step in episode['steps']:
            # Extract grid state
            grid_obs = step['observation']['grid']
            if isinstance(grid_obs, dict) and grid_obs.get('type') == 'ndarray':
                grid = grid_obs['data']
            else:
                grid = grid_obs

            # Extract action
            action = step['action']
            if isinstance(action, dict) and action.get('type') == 'ndarray':
                action_vals = action['data']
            else:
                action_vals = action

            viz_step = {
                'step': step['step'],
                'grid': grid,
                'action': {
                    'x': int(action_vals[0]) if len(action_vals) > 0 else 0,
                    'y': int(action_vals[1]) if len(action_vals) > 1 else 0,
                    'building_type': int(action_vals[2]) if len(action_vals) > 2 else 0
                },
                'reward': step['reward'],
                'info': step['info']
            }

            viz_data['steps'].append(viz_step)

        with open(output_path, 'w') as f:
            json.dump(viz_data, f)

        print(f"Exported episode to {output_path}")


def print_trajectory_summary(trajectory_dir: str = "./trajectories"):
    """Print summary of all recorded trajectories."""
    loader = TrajectoryLoader(trajectory_dir)
    episodes = loader.list_episodes()

    if not episodes:
        print("No trajectories found.")
        return

    print(f"\nTrajectory Summary ({len(episodes)} episodes)")
    print("=" * 80)

    total_rewards = [e['total_reward'] for e in episodes]
    lengths = [e['length'] for e in episodes]

    print(f"Total Reward: min={min(total_rewards):.2f}, max={max(total_rewards):.2f}, "
          f"mean={np.mean(total_rewards):.2f}, std={np.std(total_rewards):.2f}")
    print(f"Episode Length: min={min(lengths)}, max={max(lengths)}, "
          f"mean={np.mean(lengths):.1f}, std={np.std(lengths):.1f}")

    print("\nTop 5 Episodes by Reward:")
    print("-" * 80)
    for i, episode in enumerate(loader.get_best_episodes(5), 1):
        print(f"{i}. Episode {episode['episode_num']:6d} - Reward: {episode['total_reward']:8.2f}, "
              f"Length: {episode['length']:4d}, Time: {episode['end_time']}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Trajectory analysis tools')
    parser.add_argument('--dir', type=str, default='./trajectories',
                       help='Trajectory directory')
    parser.add_argument('--summary', action='store_true',
                       help='Print summary of trajectories')
    parser.add_argument('--export', type=str,
                       help='Export specific episode for visualization (episode filepath)')
    parser.add_argument('--output', type=str, default='./trajectory_viz.json',
                       help='Output path for exported visualization')

    args = parser.parse_args()

    if args.summary:
        print_trajectory_summary(args.dir)
    elif args.export:
        loader = TrajectoryLoader(args.dir)
        loader.export_for_visualization(args.export, args.output)
    else:
        parser.print_help()
