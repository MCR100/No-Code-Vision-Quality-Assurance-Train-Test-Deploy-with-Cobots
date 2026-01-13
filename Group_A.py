from xarm.wrapper import XArmAPI
from xarm_moves import move_to_xyz_down
import time

def vacuum_off(arm):
    """Turn OFF the vacuum gripper."""
    code = arm.set_suction_cup(False, wait=False, delay_sec=0)
    if code != 0:
        raise RuntimeError(f"Failed to turn vacuum OFF (code {code})")
    print("Vacuum OFF")

def main():
    # Connect to robot
    arm = XArmAPI("192.168.1.200", is_radian=False)
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)

    # Define your three target points (X, Y, Z) in mm
    waypoints = [
        (390.7, -198.9,121.4),   # Point 1
        (390.7, -198.9,21.3),   # Point 2
        (390.7, -198.9,121.4)    # Point 3
    ]

    # Move through all points sequentially
    for i, (x, y, z) in enumerate(waypoints, start=1):
        print(f"Moving to point {i}: ({x}, {y}, {z})")
        move_to_xyz_down(arm, x=x, y=y, z=z, speed=150, acc=1000)
        time.sleep(0.5)  # small dwell time between points

        # Turn off vacuum after reaching the second point
        if i == 2:
            vacuum_off(arm)

    print("Completed all points.")
    arm.disconnect()

if __name__ == "__main__":
    main()