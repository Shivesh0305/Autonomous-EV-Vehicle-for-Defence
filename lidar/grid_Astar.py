from rplidar import RPLidar
import numpy as np
import matplotlib.pyplot as plt
import time
import heapq
from scipy.ndimage import binary_dilation

PORT = 'COM8'

GRID_SIZE = 200
SCALE = 20

grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)

robot_x = 0
robot_y = 0
robot_theta = 0

prev_points = None
goal = None

# 🔵 A*
def heuristic(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def astar(grid, start, goal):
    rows, cols = grid.shape
    open_set = [(0, start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            return path

        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            n = (current[0]+dx, current[1]+dy)

            if 0 <= n[0] < rows and 0 <= n[1] < cols:
                if grid[n] == 1:
                    continue

                g = g_score[current] + 1

                if n not in g_score or g < g_score[n]:
                    g_score[n] = g
                    f = g + heuristic(n, goal)
                    heapq.heappush(open_set, (f, n))
                    came_from[n] = current
    return []

# 🔴 CLICK HANDLER
def onclick(event):
    global goal
    if event.xdata and event.ydata:
        goal = (int(event.ydata), int(event.xdata))
        print("Goal set:", goal)

def run():
    global robot_x, robot_y, robot_theta, prev_points, goal, grid

    lidar = RPLidar(PORT, timeout=3)
    center = GRID_SIZE // 2

    plt.ion()
    fig, ax = plt.subplots()
    fig.canvas.mpl_connect('button_press_event', onclick)

    try:
        lidar.stop_motor()
        lidar.clear_input()
        time.sleep(1)
        lidar.get_health()
        lidar.start_motor()
        time.sleep(2)

        for scan in lidar.iter_scans(max_buf_meas=200):

            # 🔵 DECAY
            grid *= 0.995

            current_points = []

            # 🔵 PROCESS SCAN
            for (_, angle, distance) in scan:
                if distance == 0:
                    continue

                rad = np.deg2rad(angle)

                x = distance * np.cos(rad)
                y = distance * np.sin(rad)

                current_points.append((x, y))

            # 🔴 ESTIMATE MOTION (VERY BASIC)
            if prev_points is not None:
                dx = np.mean([p[0] for p in current_points]) - np.mean([p[0] for p in prev_points])
                dy = np.mean([p[1] for p in current_points]) - np.mean([p[1] for p in prev_points])

                robot_x -= dx * 0.1
                robot_y -= dy * 0.1

            prev_points = current_points

            #  UPDATE GRID
            for (x, y) in current_points:

                gx = int(center + (robot_x + x) / SCALE)
                gy = int(center + (robot_y + y) / SCALE)

                # FREE SPACE CLEARING
                steps = int(np.hypot(x, y) / SCALE)
                for i in range(steps):
                    fx = robot_x + (i * SCALE * np.cos(np.arctan2(y, x)))
                    fy = robot_y + (i * SCALE * np.sin(np.arctan2(y, x)))

                    cx = int(center + fx / SCALE)
                    cy = int(center + fy / SCALE)

                    if 0 <= cx < GRID_SIZE and 0 <= cy < GRID_SIZE:
                        grid[cx][cy] -= 1
                        grid[cx][cy] = max(grid[cx][cy], -10)

                if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
                    grid[gx][gy] += 3
                    grid[gx][gy] = min(grid[gx][gy], 20)

            binary = (grid > 5).astype(int)
            inflated = binary_dilation(binary, iterations=2)

            #  START POSITION
            start = (int(center + robot_x / SCALE),
                     int(center + robot_y / SCALE))

            path = []
            if goal:
                path = astar(inflated, start, goal)

            # 🔵 PLOT
            ax.clear()
            ax.imshow(inflated, cmap='gray')

            # Path
            if path:
                px, py = zip(*path)
                ax.plot(py, px, linewidth=2)

            # Robot
            ax.plot(start[1], start[0], 'ro')

            # Goal
            if goal:
                ax.plot(goal[1], goal[0], 'gx')

            ax.set_title("SLAM-like Mapping + Click-to-Go")

            plt.pause(0.01)

    except Exception as e:
        print("Error:", e)

    finally:
        lidar.stop()
        lidar.stop_motor()
        lidar.disconnect()

if __name__ == "__main__":
    run()