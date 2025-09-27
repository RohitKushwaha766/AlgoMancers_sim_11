import asyncio
import json
import websockets
from flask import Flask, request, jsonify
import threading
import random
import time

app = Flask(__name__)

# --- CORS: allow simple cross-origin calls from control page ---
@app.after_request
def add_cors_headers(resp):
    resp.headers['Access-Control-Allow-Origin'] = '*'
    resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return resp

# ---------------------------
# Globals & State Management
# ---------------------------
connected = set()
async_loop = None
collision_count = 0
goal_reached = False

# Server is the source of truth for the environment state
current_obstacles = []
current_robot_position = {}
current_goal_position = {}

CANVAS_WIDTH = 650
CANVAS_HEIGHT = 600

def initialize_state():
    """Sets the entire simulation state to its default values."""
    global current_obstacles, collision_count, goal_reached
    global current_robot_position, current_goal_position

    collision_count = 0
    goal_reached = False

    # Default robot and goal positions (as documented in README)
    current_robot_position = {"x": 320, "y": 300}
    current_goal_position = {"x": 550, "y": 80}

    current_obstacles = [
        {"x": 150, "y": 120, "size": 25},
        {"x": 450, "y": 180, "size": 25},
        {"x": 220, "y": 300, "size": 25},
        {"x": 380, "y": 380, "size": 25},
        {"x": 100, "y": 450, "size": 25},
        {"x": 500, "y": 100, "size": 25},
        {"x": 280, "y": 220, "size": 25},
        {"x": 420, "y": 320, "size": 25}
    ]
    print("✅ Default server state initialized.")

def corner_to_coords(corner: str, margin=20):
    """Convert corner names to 2D coordinates"""
    c = corner.upper()
    x = CANVAS_WIDTH - margin if "E" in c else margin
    y = CANVAS_HEIGHT - margin if ("S" in c or "B" in c) else margin
    return {"x": x, "y": y}

def generate_random_obstacles(count=8):
    """Generate random obstacle positions"""
    obstacles = []
    for _ in range(count):
        x = random.randint(50, CANVAS_WIDTH - 50)
        y = random.randint(50, CANVAS_HEIGHT - 50)
        obstacles.append({"x": x, "y": y, "size": 25})
    return obstacles

# ---------------------------
# WebSocket Handler
# ---------------------------
async def ws_handler(websocket, path=None):
    global collision_count, goal_reached, current_robot_position
    print("Client connected via WebSocket")
    connected.add(websocket)
    try:
        # Immediately send the current state to the new simulator
        initial_obstacle_msg = {"command": "set_obstacles", "obstacles": current_obstacles}
        await websocket.send(json.dumps(initial_obstacle_msg))
        initial_goal_msg = {"command": "set_goal", "position": current_goal_position}
        await websocket.send(json.dumps(initial_goal_msg))
        print("Sent initial state to new client.")

        async for message in websocket:
            try:
                data = json.loads(message)
                if isinstance(data, dict):
                    msg_type = data.get("type")
                    if msg_type == "collision" and data.get("collision"):
                        collision_count += 1
                        print(f"Collision detected! Total: {collision_count}")
                    elif msg_type == "goal_reached":
                        goal_reached = True
                        current_robot_position = data.get('robot_position', current_robot_position)
                        print(f"Goal reached! Robot at: {current_robot_position}")
            except Exception as e:
                print(f"Error processing message: {e}")
    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")
    finally:
        connected.remove(websocket)

def broadcast(msg: dict):
    if not connected: return False
    for ws in list(connected):
        try:
            asyncio.run_coroutine_threadsafe(ws.send(json.dumps(msg)), async_loop)
        except Exception as e:
            print(f"Error broadcasting message: {e}")
    return True

# ---------------------------
# Movement Endpoints
# ---------------------------
@app.route('/move', methods=['POST'])
def move():
    global goal_reached, current_robot_position
    data = request.get_json()
    if not data or 'x' not in data or 'y' not in data:
        return jsonify({'error': 'Missing "x" and "y" parameters.'}), 400

    goal_reached = False
    # Update server's knowledge of the robot's target position
    current_robot_position = {"x": data['x'], "y": data['y']}
    msg = {"command": "move", "target": current_robot_position}

    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'move command sent', 'command': msg})

@app.route('/move_rel', methods=['POST'])
def move_rel():
    global goal_reached
    data = request.get_json()
    if not data or 'angle' not in data or 'distance' not in data:
        return jsonify({'error': 'Missing "angle" and "distance" parameters.'}), 400

    goal_reached = False
    msg = {"command": "move_relative", "angle": data['angle'], "distance": data['distance']}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    # NOTE: Server cannot accurately know robot position after a relative move.
    return jsonify({'status': 'move relative command sent', 'command': msg})

@app.route('/stop', methods=['POST'])
def stop():
    if not broadcast({"command": "stop"}):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'stop command sent'})

# ---------------------------
# Goal Management
# ---------------------------
@app.route('/goal', methods=['POST'])
def set_goal():
    global goal_reached, current_goal_position
    data = request.get_json() or {}
    pos = {}
    if 'corner' in data:
        pos = corner_to_coords(str(data['corner']))
    elif 'x' in data and 'y' in data:
        pos = {"x": float(data['x']), "y": float(data['y'])}
    else:
        return jsonify({'error': 'Provide {"corner":"NE"} OR {"x":..,"y":..}'}), 400

    goal_reached = False
    current_goal_position = pos
    msg = {"command": "set_goal", "position": pos}

    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'goal set', 'goal': pos})

@app.route('/goal/status', methods=['GET'])
def get_goal_status():
    return jsonify({'goal_reached': goal_reached})

# ---------------------------
# Obstacles Management
# ---------------------------
@app.route('/obstacles', methods=['GET'])
def get_obstacles():
    return jsonify({'obstacles': current_obstacles})

@app.route('/obstacles/random', methods=['POST'])
def generate_obstacles_endpoint():
    global current_obstacles
    count = (request.get_json() or {}).get('count', 8)
    current_obstacles = generate_random_obstacles(count)
    msg = {"command": "set_obstacles", "obstacles": current_obstacles}
    if not broadcast(msg):
        return jsonify({'error': 'No connected simulators.'}), 400
    return jsonify({'status': 'random obstacles broadcast', 'obstacles': current_obstacles})

# ---------------------------
# System Management
# ---------------------------
@app.route('/status', methods=['GET'])
def get_status():
    return jsonify({
        'connected_simulators': len(connected),
        'collision_count': collision_count,
        'goal_reached': goal_reached
    })

# --- ✨ NEW ENDPOINT TO FIX THE 404 ERROR ---
@app.route('/state', methods=['GET'])
def get_state():
    """
    Provides the agent with the initial state needed for path planning.
    """
    return jsonify({
        'robot_position': current_robot_position,
        'goal_position': current_goal_position,
        'obstacles': current_obstacles
    })

@app.route('/reset', methods=['POST'])
def reset():
    initialize_state() # Re-initialize the entire server state
    broadcast({"command": "reset"})
    return jsonify({'status': 'system reset and new state broadcast'})

# ---------------------------
# Main Execution
# ---------------------------
def start_flask():
    print("Starting Flask server on http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=False, use_reloader=False)

async def main():
    global async_loop
    async_loop = asyncio.get_running_loop()
    ws_server = await websockets.serve(ws_handler, "localhost", 8080)
    print("WebSocket server started on ws://localhost:8080")
    await ws_server.wait_closed()

if __name__ == "__main__":
    print("🚀 Starting 2D Robot Server...")
    initialize_state() # Initialize state on startup

    flask_thread = threading.Thread(target=start_flask, daemon=True)
    flask_thread.start()
    time.sleep(1)

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")