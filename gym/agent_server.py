"""
Agent server that loads a trained RL model and provides an API for the web game.
The Next.js game will call this server to get actions from the trained agent.

Usage:
    python gym/agent_server.py --model ./models/ppo_city_builder/final_model --port 5001
"""

import argparse
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from stable_baselines3 import PPO, DQN, A2C


app = Flask(__name__)
CORS(app)

# Global model variable
model = None
model_type = None


@app.route('/', methods=['GET'])
def index():
    """Root endpoint - provides API information."""
    return jsonify({
        'message': 'RL Agent Server',
        'endpoints': {
            'GET /health': 'Check server and model status',
            'GET /info': 'Get model information',
            'POST /predict': 'Get action prediction from model'
        },
        'model_loaded': model is not None,
        'model_type': model_type
    })


def load_model(model_path):
    """Load the trained model and detect its type."""
    global model, model_type

    for model_class in [PPO, DQN, A2C]:
        try:
            model = model_class.load(model_path)
            model_type = model_class.__name__
            print(f"Successfully loaded {model_type} model from {model_path}")
            return True
        except Exception as e:
            continue

    raise ValueError(f"Could not load model from {model_path}")


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_type': model_type
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Get action prediction from the trained model.

    Expected request body:
    {
        "grid": [[0, 0, 1, ...], ...],  # 2D array of building types
        "population": 1000,
        "budget": 50000
    }

    Returns:
    {
        "action": [x, y, building_type],
        "action_details": {
            "x": 5,
            "y": 10,
            "building_type": 2
        }
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.json
        print(f"[PREDICT] Received request - Population: {data.get('population')}, Budget: {data.get('budget')}")

        # Extract observation from request
        grid = np.array(data['grid'], dtype=np.int32)
        population = np.array([data['population']], dtype=np.int32)
        budget = np.array([data['budget']], dtype=np.float32)

        # Get expected grid size from model's observation space
        expected_shape = model.observation_space['grid'].shape
        print(f"[PREDICT] Grid shape: {grid.shape}, Expected: {expected_shape}")

        # Downsample grid if it's larger than expected
        if grid.shape != expected_shape:
            from scipy.ndimage import zoom
            scale_factors = (expected_shape[0] / grid.shape[0], expected_shape[1] / grid.shape[1])
            grid = zoom(grid, scale_factors, order=0).astype(np.int32)
            print(f"[PREDICT] Downsampled grid to {grid.shape}")

        # Create observation dict matching SimplifiedCityEnv format
        observation = {
            'grid': grid,
            'population': population,
            'budget': budget
        }

        # Get action from model
        action, _states = model.predict(observation, deterministic=True)

        # Parse action (depends on action space format)
        # SimplifiedCityEnv uses MultiDiscrete([grid_size, grid_size, num_building_types])
        action_list = action.tolist() if isinstance(action, np.ndarray) else action

        # Scale action coordinates back to original grid size
        original_grid_shape = np.array(data['grid']).shape
        action_x = int(action_list[0]) if len(action_list) > 0 else 0
        action_y = int(action_list[1]) if len(action_list) > 1 else 0

        if grid.shape != original_grid_shape:
            scale_x = original_grid_shape[0] / expected_shape[0]
            scale_y = original_grid_shape[1] / expected_shape[1]
            action_x = int(action_x * scale_x)
            action_y = int(action_y * scale_y)
            print(f"[PREDICT] Scaled action coordinates: ({action_list[0]}, {action_list[1]}) -> ({action_x}, {action_y})")

        response = {
            'action': action_list,
            'action_details': {
                'x': action_x,
                'y': action_y,
                'building_type': int(action_list[2]) if len(action_list) > 2 else 0
            }
        }

        print(f"[PREDICT] Returning action: x={response['action_details']['x']}, y={response['action_details']['y']}, type={response['action_details']['building_type']}")
        return jsonify(response)

    except Exception as e:
        print(f"[PREDICT] Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400


@app.route('/info', methods=['GET'])
def info():
    """Get information about the loaded model."""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    return jsonify({
        'model_type': model_type,
        'policy': str(type(model.policy).__name__),
        'observation_space': str(model.observation_space),
        'action_space': str(model.action_space)
    })


def main():
    parser = argparse.ArgumentParser(description='RL Agent API Server')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--port', type=int, default=5001,
                        help='Port to run server on (default: 5001)')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Host to bind to (default: 127.0.0.1)')

    args = parser.parse_args()

    # Load the model
    load_model(args.model)

    # Start the server
    print(f"\nAgent server starting on http://{args.host}:{args.port}")
    print(f"Model type: {model_type}")
    print("\nEndpoints:")
    print(f"  GET  /health  - Health check")
    print(f"  GET  /info    - Model information")
    print(f"  POST /predict - Get action prediction")
    print("\nPress Ctrl+C to stop")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
