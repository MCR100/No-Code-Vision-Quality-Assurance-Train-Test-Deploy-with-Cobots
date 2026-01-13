from xarm.wrapper import XArmAPI
import time

def move_to_xyz_down(arm, x, y, z, speed=40, acc=400, radius=-1.0, wait=True):
    """Move the TCP to (x, y, z) with tool facing down (180, 0, 0)."""
    arm.set_state(4)   # stop any previous motion
    arm.set_mode(0)    # position/trajectory mode
    arm.set_state(0)   # ready
    code = arm.set_position(x, y, z, 180, 0, 0, speed=speed, mvacc=acc,
                            radius=radius, wait=wait)
    if code != 0:
        raise RuntimeError(f"set_position failed (code {code})")

def vacuum_on(arm):
    """Turn ON the vacuum gripper."""
    arm.set_state(0)
    code = arm.set_suction_cup(True, wait=False, delay_sec=0)
    if code != 0:
        raise RuntimeError(f"Failed to turn vacuum ON (code {code})")
    print("Vacuum ON")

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

    try:
        # Define 3 key poses
        point_above   = (390.7, 14.5, 106)   # Above object
        point_contact = (390.7, 14.5, -14.6)  # Contact / pick
        point_lift    = (390.7, 14.5, 106)   # Lift back up

        # 1. Move above object
        move_to_xyz_down(arm, *point_above, speed=120, acc=2000)

        # 2. Move down to contact point and turn vacuum ON
        move_to_xyz_down(arm, *point_contact, speed=50, acc=1000)
        vacuum_on(arm)
        time.sleep(0.3)  # small dwell to ensure suction grip

        # 3. Lift back up and turn vacuum OFF
        move_to_xyz_down(arm, *point_lift, speed=120, acc=2000)

        print("Pick sequence completed successfully.")

    except Exception as e:
        print(f"Error: {e}")
        vacuum_off(arm)  # fail-safe release if something goes wrong
    finally:
        arm.disconnect()

if __name__ == "__main__":
    main()
