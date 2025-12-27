"""
Stable-Baselines3 callback for recording trajectories during training.

Usage:
    from trajectory_callback import TrajectoryRecorderCallback

    callback = TrajectoryRecorderCallback(
        save_dir="./trajectories",
        record_freq=10,  # Record every 10th episode
        save_best=True
    )

    model.learn(total_timesteps=100000, callback=callback)
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from trajectory_recorder import TrajectoryRecorder
from pathlib import Path


class TrajectoryRecorderCallback(BaseCallback):
    """
    Callback for recording trajectories during training.

    Records complete episodes including observations, actions, rewards, and info.
    Can record all episodes or only the best ones.
    """

    def __init__(
        self,
        save_dir: str = "./trajectories",
        record_freq: int = 1,
        record_best_only: bool = False,
        save_best: bool = True,
        max_episodes: int = 100,
        verbose: int = 1
    ):
        """
        Initialize trajectory recorder callback.

        Args:
            save_dir: Directory to save trajectories
            record_freq: Record every N episodes (1 = record all)
            record_best_only: Only save episodes that beat the current best reward
            save_best: Always save episodes with new best rewards
            max_episodes: Maximum number of episodes to keep
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.record_freq = record_freq
        self.record_best_only = record_best_only
        self.save_best = save_best
        self.max_episodes = max_episodes

        self.recorder = TrajectoryRecorder(save_dir, max_episodes)
        self.episode_count = 0
        self.best_reward = -np.inf

        # Episode tracking
        self.current_obs = None
        self.episode_recording = False

    def _on_training_start(self) -> None:
        """Called before training starts."""
        if self.verbose > 0:
            print(f"TrajectoryRecorder: Saving to {self.save_dir}")
            print(f"  Recording frequency: every {self.record_freq} episode(s)")
            print(f"  Max episodes: {self.max_episodes}")
            print(f"  Record best only: {self.record_best_only}")

    def _on_step(self) -> bool:
        """
        Called after each environment step.

        Returns:
            True to continue training, False to stop
        """
        # Check if this is the start of a new episode
        if not self.episode_recording:
            # Check if we should record this episode
            should_record = (self.episode_count % self.record_freq == 0)

            if should_record and not self.record_best_only:
                self.recorder.start_episode(self.episode_count)
                self.episode_recording = True

        # Record step if we're recording this episode
        if self.episode_recording:
            # Get the most recent transition
            if len(self.locals.get('infos', [])) > 0:
                obs = self.locals['new_obs'][0]  # First env observation
                action = self.locals['actions'][0]
                reward = self.locals['rewards'][0]
                done = self.locals['dones'][0]
                info = self.locals['infos'][0]

                # Check for episode end
                terminated = info.get('TimeLimit.truncated', False) is False and done
                truncated = info.get('TimeLimit.truncated', False)

                self.recorder.record_step(
                    observation=obs,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info
                )

                # If episode ended, finalize it
                if done:
                    episode_reward = self.recorder.current_episode['total_reward']
                    episode_length = self.recorder.current_episode['length']

                    # Determine if we should save this episode
                    should_save = True
                    is_best = episode_reward > self.best_reward

                    if is_best:
                        self.best_reward = episode_reward
                        if self.verbose > 0:
                            print(f"\nNew best episode! Reward: {episode_reward:.2f}")

                    # Save the episode
                    if should_save:
                        filepath = self.recorder.end_episode(save=True)
                        if self.verbose > 1:
                            print(f"Saved episode {self.episode_count}: "
                                  f"reward={episode_reward:.2f}, length={episode_length}, "
                                  f"path={filepath}")

                    self.episode_recording = False
                    self.episode_count += 1

        return True

    def _on_training_end(self) -> None:
        """Called when training ends."""
        if self.verbose > 0:
            print(f"\nTrajectoryRecorder: Recorded {self.episode_count} episodes")
            print(f"  Best reward: {self.best_reward:.2f}")
            print(f"  Trajectories saved to: {self.save_dir}")


class BestTrajectoryCallback(BaseCallback):
    """
    Simplified callback that only records the best N trajectories.
    More memory-efficient for long training runs.
    """

    def __init__(
        self,
        save_dir: str = "./trajectories/best",
        top_n: int = 10,
        verbose: int = 1
    ):
        """
        Initialize best trajectory recorder.

        Args:
            save_dir: Directory to save best trajectories
            top_n: Number of best episodes to keep
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.top_n = top_n

        self.recorder = TrajectoryRecorder(save_dir, max_episodes=top_n)
        self.episode_count = 0
        self.best_rewards = []  # List of (reward, episode_num) tuples
        self.min_best_reward = -np.inf

        self.episode_recording = False
        self.episode_buffer = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'infos': []
        }

    def _on_step(self) -> bool:
        """Record step and save only if it's a top episode."""
        # Always record the current episode in buffer
        if not self.episode_recording:
            self.episode_recording = True
            self.episode_buffer = {
                'observations': [],
                'actions': [],
                'rewards': [],
                'infos': []
            }

        if len(self.locals.get('infos', [])) > 0:
            obs = self.locals['new_obs'][0]
            action = self.locals['actions'][0]
            reward = self.locals['rewards'][0]
            done = self.locals['dones'][0]
            info = self.locals['infos'][0]

            self.episode_buffer['observations'].append(obs)
            self.episode_buffer['actions'].append(action)
            self.episode_buffer['rewards'].append(reward)
            self.episode_buffer['infos'].append(info)

            if done:
                episode_reward = sum(self.episode_buffer['rewards'])

                # Check if this episode is good enough to save
                should_save = (
                    len(self.best_rewards) < self.top_n or
                    episode_reward > self.min_best_reward
                )

                if should_save:
                    # Save this episode
                    self.recorder.start_episode(self.episode_count)

                    for i, (o, a, r, inf) in enumerate(zip(
                        self.episode_buffer['observations'],
                        self.episode_buffer['actions'],
                        self.episode_buffer['rewards'],
                        self.episode_buffer['infos']
                    )):
                        is_last = (i == len(self.episode_buffer['rewards']) - 1)
                        self.recorder.record_step(o, a, r, is_last, False, inf)

                    self.recorder.end_episode(save=True)

                    # Update best rewards list
                    self.best_rewards.append((episode_reward, self.episode_count))
                    self.best_rewards.sort(reverse=True)
                    self.best_rewards = self.best_rewards[:self.top_n]

                    if len(self.best_rewards) == self.top_n:
                        self.min_best_reward = self.best_rewards[-1][0]

                    if self.verbose > 0:
                        print(f"\nSaved top episode {self.episode_count}: "
                              f"reward={episode_reward:.2f} "
                              f"(rank {len([r for r, _ in self.best_rewards if r >= episode_reward])}/{self.top_n})")

                self.episode_recording = False
                self.episode_count += 1

        return True
