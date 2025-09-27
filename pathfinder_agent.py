import requests
import time
import math
import heapq
from typing import List, Tuple, Optional, Dict

# --- General Configuration ---
API_BASE_URL = "http://localhost:5001"
CANVAS_WIDTH = 650
CANVAS_HEIGHT = 600
ROBOT_RADIUS = 18

# --- A* (Global Planner) Configuration ---
GRID_CELL_SIZE = 20
A_STAR_SAFETY_MARGIN = 10  # Extra buffer for the global path

# --- Path Smoothing Configuration ---
PATH_SMOOTHING_MARGIN = 10 # Extra buffer for checking line-of-sight

# --- Potential Field (Local Planner) Configuration ---
ATTRACTIVE_FORCE_GAIN = 150.0       # How strongly the robot is pulled to the target
REPULSIVE_FORCE_GAIN = 800000.0     # How strongly the robot is pushed from obstacles
OBSTACLE_INFLUENCE_RADIUS = 90.0    # How far away an obstacle starts to have an effect
STEP_SIZE = 10.0                    # How far the robot moves in each iteration
WAYPOINT_THRESHOLD = 15.0           # How close the robot needs to be to a waypoint
GOAL_THRESHOLD = 5.0                # How close the robot needs to be to the final goal
MAX_ITERATIONS_PER_WAYPOINT = 200   # Failsafe to prevent getting stuck

class PathfinderAgent:
    """
    A hybrid pathfinding agent using A* for global route planning and a
    Potential Field algorithm for local navigation and obstacle avoidance.

    The agent operates in the following sequence:
    1. Fetches the environment state (robot, goal, obstacles) from the API.
    2. Plans a high-level path from start to goal using A*, avoiding obstacles.
    3. Smooths the A* path by removing unnecessary waypoints.
    4. Navigates between waypoints using the Potential Field method for real-time
       adjustments and local obstacle avoidance.
    """

    def __init__(self):
        """Initializes the agent and its state variables."""
        self.api_url: str = API_BASE_URL
        self.obstacles: List[Dict] = []
        self.grid: List[List[int]] = []
        self.grid_width: int = 0
        self.grid_height: int = 0

        self.start_pos: Optional[Tuple[float, float]] = None
        self.goal_pos: Optional[Tuple[float, float]] = None
        self.current_pos: Optional[Tuple[float, float]] = None
        print("🤖 Hybrid Pathfinding Agent initialized.")

    def fetch_environment_state(self) -> bool:
        """
        Fetches the complete environment state (obstacles, robot position, goal
        position) from the simulator's API.

        Returns:
            bool: True if the state was successfully fetched, False otherwise.
        """
        print(f"📡 Fetching environment state from {self.api_url}...")
        try:
            # Fetch obstacles
            obs_response = requests.get(f"{self.api_url}/obstacles", timeout=5)
            obs_response.raise_for_status()
            self.obstacles = obs_response.json().get('obstacles', [])
            print(f"✅ Found {len(self.obstacles)} obstacles.")

            # Fetch robot and goal state
            state_response = requests.get(f"{self.api_url}/state", timeout=5)
            state_response.raise_for_status()
            state_data = state_response.json()

            robot_pos = state_data.get('robot_position')
            goal_pos = state_data.get('goal_position')

            if not robot_pos or not goal_pos:
                print("❌ State Error: Could not retrieve valid robot/goal positions.")
                return False

            self.start_pos = (robot_pos['x'], robot_pos['y'])
            self.goal_pos = (goal_pos['x'], goal_pos['y'])
            self.current_pos = self.start_pos

            print(f"✅ Start position set to: {self.start_pos}")
            print(f"✅ Goal position set to: {self.goal_pos}")
            return True

        except requests.exceptions.RequestException as e:
            print(f"❌ API Error: Could not fetch environment state. Details: {e}")
            return False

    def build_grid(self):
        """
        Builds a 2D grid representation of the environment for A* planning.
        Cells are marked as 'impassable' (1) if they are too close to an
        obstacle, considering the robot's size and a safety margin.
        """
        self.grid_width = math.ceil(CANVAS_WIDTH / GRID_CELL_SIZE)
        self.grid_height = math.ceil(CANVAS_HEIGHT / GRID_CELL_SIZE)
        self.grid = [[0 for _ in range(self.grid_width)] for _ in range(self.grid_height)]

        for y in range(self.grid_height):
            for x in range(self.grid_width):
                cell_center_x = x * GRID_CELL_SIZE + GRID_CELL_SIZE / 2
                cell_center_y = y * GRID_CELL_SIZE + GRID_CELL_SIZE / 2

                for obs in self.obstacles:
                    # Inflate obstacle radius for safe pathing
                    total_radius = obs['size'] / 2 + ROBOT_RADIUS + A_STAR_SAFETY_MARGIN
                    if math.dist((cell_center_x, cell_center_y), (obs['x'], obs['y'])) < total_radius:
                        self.grid[y][x] = 1 # Mark cell as obstacle
                        break

    def astar_pathfinding(self) -> Optional[List[Tuple[float, float]]]:
        """
        Finds a path from the start to the goal using the A* algorithm on the
        pre-built grid.

        Returns:
            Optional[List[Tuple[float, float]]]: A list of world coordinate
            waypoints, or None if no path is found.
        """
        print("🧠 Planning global route with A*...")
        if not self.start_pos or not self.goal_pos:
            print("❌ A* Error: Start or goal position not set.")
            return None

        self.build_grid()
        start_node = (int(self.start_pos[0] // GRID_CELL_SIZE), int(self.start_pos[1] // GRID_CELL_SIZE))
        end_node = (int(self.goal_pos[0] // GRID_CELL_SIZE), int(self.goal_pos[1] // GRID_CELL_SIZE))

        if self.grid[start_node[1]][start_node[0]] == 1:
            print("❌ A* Error: Start position is blocked.")
            return None
        if self.grid[end_node[1]][end_node[0]] == 1:
            print("❌ A* Error: Goal position is blocked.")
            return None

        open_set = [(0, start_node)]
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        
        g_score = { (x,y): float('inf') for y in range(self.grid_height) for x in range(self.grid_width) }
        g_score[start_node] = 0
        
        f_score = { (x,y): float('inf') for y in range(self.grid_height) for x in range(self.grid_width) }
        f_score[start_node] = math.dist(start_node, end_node)

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == end_node:
                path = self._reconstruct_path(came_from, current)
                print(f"✅ Global route found with {len(path)} waypoints.")
                return path

            # Explore neighbors (8 directions)
            for dx, dy in [(0,1), (0,-1), (1,0), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)]:
                neighbor = (current[0] + dx, current[1] + dy)

                if not (0 <= neighbor[0] < self.grid_width and 0 <= neighbor[1] < self.grid_height):
                    continue
                if self.grid[neighbor[1]][neighbor[0]] == 1:
                    continue

                tentative_g_score = g_score[current] + math.dist(current, neighbor)

                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + math.dist(neighbor, end_node)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        print("❌ A* failed to find a global path.")
        return None

    def _reconstruct_path(self, came_from: Dict, current: Tuple[int, int]) -> List[Tuple[float, float]]:
        """Helper function to trace the A* path back from goal to start."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        # Convert grid coordinates back to world coordinates
        return [(x * GRID_CELL_SIZE + GRID_CELL_SIZE / 2, y * GRID_CELL_SIZE + GRID_CELL_SIZE / 2) for x, y in path]

    def is_path_segment_clear(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> bool:
        """
        Checks if a straight line between two points collides with any obstacles.

        Args:
            p1 (Tuple[float, float]): The starting point of the segment.
            p2 (Tuple[float, float]): The ending point of the segment.

        Returns:
            bool: True if the path is clear, False otherwise.
        """
        dist = math.dist(p1, p2)
        num_checks = max(2, int(dist / 5)) # Check every 5 pixels

        for i in range(num_checks + 1):
            t = i / num_checks
            px = p1[0] * (1 - t) + p2[0] * t
            py = p1[1] * (1 - t) + p2[1] * t
            for obs in self.obstacles:
                total_radius = obs['size'] / 2 + ROBOT_RADIUS + PATH_SMOOTHING_MARGIN
                if math.dist((px, py), (obs['x'], obs['y'])) < total_radius:
                    return False
        return True

    def smooth_path(self, path: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """
        Smooths a path by removing redundant waypoints using a line-of-sight check.

        Args:
            path (List[Tuple[float, float]]): The raw path from A*.

        Returns:
            List[Tuple[float, float]]: The simplified, smoothed path.
        """
        if len(path) < 3:
            return path
        print("✨ Smoothing the path...")
        smoothed_path = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self.is_path_segment_clear(path[i], path[j]):
                    break
                j -= 1
            smoothed_path.append(path[j])
            i = j
        print(f"✅ Path smoothed from {len(path)} to {len(smoothed_path)} waypoints.")
        return smoothed_path

    def calculate_net_force(self, target_pos: Tuple[float, float]) -> Tuple[float, float]:
        """
        Calculates the net force (attractive + repulsive) acting on the robot.

        Args:
            target_pos (Tuple[float, float]): The current waypoint the robot is moving towards.

        Returns:
            Tuple[float, float]: The (fx, fy) components of the net force vector.
        """
        if not self.current_pos:
            return (0.0, 0.0)

        # Attractive force towards the target waypoint
        dx_att, dy_att = target_pos[0] - self.current_pos[0], target_pos[1] - self.current_pos[1]
        dist_to_target = math.hypot(dx_att, dy_att)
        
        force_att_x = (dx_att / dist_to_target) * ATTRACTIVE_FORCE_GAIN if dist_to_target > 0 else 0
        force_att_y = (dy_att / dist_to_target) * ATTRACTIVE_FORCE_GAIN if dist_to_target > 0 else 0

        # Repulsive forces from all obstacles within the influence radius
        force_rep_x, force_rep_y = 0.0, 0.0
        for obs in self.obstacles:
            dist_to_obs = math.dist(self.current_pos, (obs['x'], obs['y']))
            if 0 < dist_to_obs < OBSTACLE_INFLUENCE_RADIUS:
                dx_rep = self.current_pos[0] - obs['x']
                dy_rep = self.current_pos[1] - obs['y']
                
                # Force magnitude increases quadratically as distance decreases
                magnitude = REPULSIVE_FORCE_GAIN * (1/dist_to_obs - 1/OBSTACLE_INFLUENCE_RADIUS) / (dist_to_obs**2)
                
                force_rep_x += (dx_rep / dist_to_obs) * magnitude
                force_rep_y += (dy_rep / dist_to_obs) * magnitude

        return (force_att_x + force_rep_x, force_att_y + force_rep_y)

    def run(self):
        """The main execution pipeline for the agent."""
        if not self.fetch_environment_state() or not self.start_pos or not self.goal_pos:
            return

        raw_path = self.astar_pathfinding()
        if not raw_path:
            return

        smoothed_path = self.smooth_path(raw_path)
        # Ensure the final, exact goal position is the last point in the path
        if math.dist(smoothed_path[-1], self.goal_pos) > 1:
            smoothed_path.append(self.goal_pos)

        print("\n🚀 Starting navigation...")
        for i, waypoint in enumerate(smoothed_path):
            is_final_waypoint = (i == len(smoothed_path) - 1)
            waypoint_name = 'Goal' if is_final_waypoint else f'Waypoint {i+1}'
            print(f"\n--- Navigating to {waypoint_name}: ({int(waypoint[0])}, {int(waypoint[1])}) ---")

            iteration_count = 0
            threshold = GOAL_THRESHOLD if is_final_waypoint else WAYPOINT_THRESHOLD

            while self.current_pos and math.dist(self.current_pos, waypoint) > threshold:
                if iteration_count >= MAX_ITERATIONS_PER_WAYPOINT:
                    print(f"❌ Max iterations reached for {waypoint_name}. Moving to next target.")
                    break

                net_force = self.calculate_net_force(waypoint)
                force_mag = math.hypot(*net_force)

                if force_mag > 0:
                    # Normalize the force vector and move one step
                    direction = (net_force[0] / force_mag, net_force[1] / force_mag)
                    next_pos = (self.current_pos[0] + direction[0] * STEP_SIZE,
                                self.current_pos[1] + direction[1] * STEP_SIZE)
                    try:
                        payload = {'x': int(next_pos[0]), 'y': int(next_pos[1])}
                        requests.post(f"{self.api_url}/move", json=payload, timeout=3)
                        self.current_pos = next_pos
                    except requests.exceptions.RequestException as e:
                        print(f"❌ API Error during move: {e}")
                        return

                iteration_count += 1
                time.sleep(0.08) # Control loop frequency

        print("\n🎉 Goal should be reached!")


if __name__ == "__main__":
    agent = PathfinderAgent()
    agent.run()