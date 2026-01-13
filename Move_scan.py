from xarm.wrapper import XArmAPI
from xarm_moves import move_to_xyz_down

def main():
    arm = XArmAPI("192.168.1.200", is_radian=False)  # update IP
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)

    # Example target (mm) with TCP facing down (180,0,0)
    move_to_xyz_down(arm, x=263.6, y=14.5, z=91.1, speed=100, acc=1000)

    # Done
    arm.disconnect()

if __name__ == "__main__":
    main()