import threading
from types import SimpleNamespace

from wrs_agent.nodes.fafu.arm import FafuArm

CONFIG = {
    "arm": {"speed": 5, "path_step_deg": 1.5, "chunk": 60, "arrive_tolerance": 0.04},
    "gripper": {"open_m": 0.085, "close_deg": -120.0, "force": 160, "effort": 220},
}


class FakeHardware:
    _GRIPPER_VEL_DEFAULT = 1.0
    _GRASP_VEL_DEFAULT = 0.5

    def __init__(self):
        self.is_servoing = False
        self.servo_ends = 0
        self.jaw = []
        self.servo_aborted_reason = None

    def servo_start(self, opts):
        self.is_servoing = True

    def servo_end(self, mode):
        self.servo_ends += 1
        self.is_servoing = False

    def servo_j(self, joints):
        return True

    def gripper_control(self, angle, *, effort, vel, block):
        self.jaw.append((threading.current_thread().name, angle, effort, block))

    def _wait_until_gripper_done(self, target, **kwargs):
        return SimpleNamespace(grasped=True)


def test_gripper_is_sent_by_the_servo_thread_without_ending_the_session():
    arm = FafuArm(CONFIG, execute=True)
    arm.hw = FakeHardware()
    arm._servo_options = lambda: None
    arm._hold_q = [0.0] * 6
    arm._start_servo()
    try:
        assert arm.grasp()
        arm.open()
    finally:
        ends = arm.hw.servo_ends
        arm._stop_hold()
    assert ends == 0
    assert [(name, block) for name, _, _, block in arm.hw.jaw] == [
        ("fafu-servo", False), ("fafu-servo", False),
    ]
    assert arm.hw.jaw[0][2] == 220
