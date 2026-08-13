from rplidar import RPLidar
import numpy as np
import matplotlib.pyplot as plt
import time

PORT = 'COM8'

def run_smooth_navigation():
    lidar = RPLidar(PORT, timeout=3)

    prev_angle = 0  # for smoothing

    try:
        print("Initializing LiDAR...")

        # 🔥 INIT
        lidar.stop_motor()
        lidar.clear_input()
        time.sleep(1)

        lidar.get_health()

        lidar.start_motor()
        time.sleep(2)

        plt.ion()
        fig, ax = plt.subplots()

        for scan in lidar.iter_scans(max_buf_meas=200):

            x = []
            y = []

            force_x = 0
            force_y = 0

            for (_, angle, distance) in scan:

                if distance == 0:
                    continue

                rad = np.deg2rad(angle)

                # Map points
                px = distance * np.cos(rad)
                py = distance * np.sin(rad)

                x.append(px)
                y.append(py)

                # 🔴 REPULSIVE FORCE (closer = stronger)
                strength = 1000 / (distance + 1)

                force_x -= strength * np.cos(rad)
                force_y -= strength * np.sin(rad)

            # 🟢 ADD FORWARD BIAS (keeps robot moving forward)
            force_y += 2

            # 🎯 RESULTANT DIRECTION
            angle = np.arctan2(force_y, force_x)

            # 🔵 SMOOTHING
            alpha = 0.2
            smooth_angle = alpha * angle + (1 - alpha) * prev_angle
            prev_angle = smooth_angle

            # Convert to arrow
            dx = 1000 * np.cos(smooth_angle)
            dy = 1000 * np.sin(smooth_angle)

            # 🔵 PLOT
            ax.clear()
            ax.scatter(x, y, s=5)

            ax.arrow(0, 0, dx, dy, width=50)

            ax.set_xlim(-3000, 3000)
            ax.set_ylim(-3000, 3000)
            ax.set_title("Smooth Path Navigation")

            plt.pause(0.01)

    except Exception as e:
        print("Error:", e)

    finally:
        print("Stopping LiDAR...")
        lidar.stop()
        lidar.stop_motor()
        lidar.disconnect()


if __name__ == "__main__":
    run_smooth_navigation()