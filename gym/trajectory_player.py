"""
Trajectory player server for replaying recorded episodes in the web game.

Usage:
    uv run python gym/trajectory_player.py --trajectory ./trajectories/episode_000001_20250127_120000.pkl
"""

import argparse
import pickle
import json
from flask import Flask, jsonify
from flask_cors import CORS
from pathlib import Path
from trajectory_recorder import TrajectoryLoader


app = Flask(__name__)
CORS(app)

# Global state
current_trajectory = None
current_step = 0
is_playing = False
playback_speed = 1.0  # Steps per second


def load_trajectory(filepath: str):
    """Load a trajectory file."""
    global current_trajectory, current_step

    with open(filepath, 'rb') as f:
        current_trajectory = pickle.load(f)
        current_step = 0

    print(f"Loaded trajectory: {filepath}")
    print(f"  Episodes: {current_trajectory['episode_num']}")
    print(f"  Steps: {current_trajectory['length']}")
    print(f"  Total Reward: {current_trajectory['total_reward']:.2f}")


@app.route('/', methods=['GET'])
def index():
    """Root endpoint."""
    return jsonify({
        'message': 'Trajectory Player Server',
        'endpoints': {
            'GET /info': 'Get trajectory information',
            'GET /step': 'Get next step',
            'POST /reset': 'Reset to beginning',
            'POST /seek/<step>': 'Jump to specific step'
        },
        'trajectory_loaded': current_trajectory is not None
    })


@app.route('/info', methods=['GET'])
def info():
    """Get information about loaded trajectory."""
    if current_trajectory is None:
        return jsonify({'error': 'No trajectory loaded'}), 400

    return jsonify({
        'episode_num': current_trajectory['episode_num'],
        'total_reward': current_trajectory['total_reward'],
        'length': current_trajectory['length'],
        'current_step': current_step,
        'start_time': current_trajectory['start_time'],
        'end_time': current_trajectory['end_time']
    })


@app.route('/step', methods=['GET'])
def get_step():
    """Get the next step in the trajectory."""
    global current_step

    if current_trajectory is None:
        return jsonify({'error': 'No trajectory loaded'}), 400

    if current_step >= len(current_trajectory['steps']):
        return jsonify({'done': True, 'current_step': current_step})

    step_data = current_trajectory['steps'][current_step]

    # Extract action details
    action = step_data['action']
    if isinstance(action, dict) and action.get('type') == 'ndarray':
        action_vals = action['data']
    else:
        action_vals = action

    response = {
        'done': False,
        'step': current_step,
        'action': {
            'x': int(action_vals[0]) if len(action_vals) > 0 else 0,
            'y': int(action_vals[1]) if len(action_vals) > 1 else 0,
            'building_type': int(action_vals[2]) if len(action_vals) > 2 else 0
        },
        'reward': step_data['reward'],
        'info': step_data['info'],
        'cumulative_reward': sum(
            current_trajectory['steps'][i]['reward']
            for i in range(current_step + 1)
        )
    }

    current_step += 1
    return jsonify(response)


@app.route('/reset', methods=['POST'])
def reset():
    """Reset trajectory to the beginning."""
    global current_step
    current_step = 0
    return jsonify({'current_step': current_step})


@app.route('/seek/<int:step>', methods=['POST'])
def seek(step: int):
    """Jump to a specific step."""
    global current_step

    if current_trajectory is None:
        return jsonify({'error': 'No trajectory loaded'}), 400

    if step < 0 or step >= len(current_trajectory['steps']):
        return jsonify({'error': 'Invalid step'}), 400

    current_step = step
    return jsonify({'current_step': current_step})


@app.route('/list', methods=['GET'])
def list_trajectories():
    """List all available trajectories."""
    loader = TrajectoryLoader('./trajectories')
    episodes = loader.list_episodes()
    return jsonify({'episodes': episodes})


def main():
    parser = argparse.ArgumentParser(description='Trajectory Player Server')
    parser.add_argument('--trajectory', type=str,
                       help='Path to trajectory file to load')
    parser.add_argument('--port', type=int, default=5002,
                       help='Port to run server on (default: 5002)')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                       help='Host to bind to (default: 127.0.0.1)')

    args = parser.parse_args()

    # Load trajectory if specified
    if args.trajectory:
        load_trajectory(args.trajectory)
    else:
        print("No trajectory specified. Server started without loaded trajectory.")
        print("Use /list endpoint to see available trajectories.")

    print(f"\nTrajectory Player starting on http://{args.host}:{args.port}")
    print("\nEndpoints:")
    print(f"  GET  /         - Server info")
    print(f"  GET  /info     - Trajectory info")
    print(f"  GET  /step     - Get next step")
    print(f"  POST /reset    - Reset to start")
    print(f"  POST /seek/<n> - Jump to step N")
    print(f"  GET  /list     - List trajectories")
    print("\nPress Ctrl+C to stop")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
