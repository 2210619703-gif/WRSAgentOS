"""FAFU arm and gripper through fafu_arm_sdk. execute=False never opens the serial port."""

import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SDK_DIR = ROOT / "fafu_arm_sdk" / "fafu_robot_python"
CONFIG = SDK_DIR / "robot.cfg"
_LIMITS = re.compile(r"^limits\.(\d+)\s*=\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)", re.M)
# One servo session streams the whole joint array. 50 Hz stays inside the 250 ms watchdog.
SERVO_HZ = 50.0
# Settling ends when no joint has moved more than STILL_RAD for STILL_S seconds.
STILL_RAD = math.radians(0.1)
STILL_S = 0.5


class Stopped(RuntimeError):
    """A stop request arrived between two path chunks."""


def read_limits(path=CONFIG):
    """robot.cfg limits in degrees -> radians: six joints and the gripper motor."""
    text = Path(path).read_text(encoding="utf-8")
    found = {
        int(m.group(1)): (math.radians(float(m.group(2))), math.radians(float(m.group(3))))
        for m in _LIMITS.finditer(text)
    }
    missing = [i for i in range(1, 8) if i not in found]
    if missing:
        raise RuntimeError(f"{path} 缺少 limits.{missing}")
    return np.array([found[i] for i in range(1, 7)], dtype=float), found[7]


def servo_samples(start, path, speed_pct, hz):
    """Pack a path into one array of joint rows, spaced for ``speed_pct`` at ``hz``."""
    velocity = max(0.05, (max(1, min(100, int(speed_pct))) / 100.0) * math.pi)
    step = velocity / hz
    points = [np.asarray(start, dtype=float)]
    points.extend(np.asarray(q, dtype=float) for q in path)
    samples = []
    for begin, end in zip(points, points[1:]):
        span = float(np.max(np.abs(end - begin)))
        count = max(1, math.ceil(span / step))
        samples.extend(
            (begin + (end - begin) * (i / count)).tolist() for i in range(1, count + 1)
        )
    return samples


def densify(start, path, step):
    """Joint points no more than ``step`` radians apart, starting after ``start``."""
    out, previous = [], np.asarray(start, dtype=float)
    for q in path:
        q = np.asarray(q, dtype=float)
        count = max(1, math.ceil(float(np.max(np.abs(q - previous))) / step))
        out.extend((previous + (q - previous) * i / count).tolist() for i in range(1, count + 1))
        previous = q
    return out


class FafuArm:
    """Thread-safe. Joint values are radians in SDK order J1..J6."""

    def __init__(self, config, *, execute, start=None, logger=print):
        self.config = config
        self.execute = bool(execute)
        self.log = logger
        self.limits, self.gripper_limits = read_limits()
        self.hw = None
        self.width = float(config["gripper"]["open_m"])
        self._q = [0.0] * 6 if start is None else [float(v) for v in start]
        self._io = threading.Lock()
        self._hold_q = None
        self._hold_pause = threading.Event()
        self._hold_stop = threading.Event()
        self._paused = threading.Event()
        self._stream = None
        self._stream_stop = None
        self._stream_done = threading.Event()
        self._stream_error = None
        self._hold_thread = None
        self._jaw_cmd = None
        self._jaw_sent = threading.Event()
        self._jaw_error = None
        # Added to every joint command so gravity sag lands the arm on the planned joints.
        self._bias = np.zeros(6)

    @property
    def speed(self):
        return max(1, min(100, int(self.config["arm"]["speed"])))

    def connect(self):
        if not self.execute:
            self.log("[arm] dry-run：不打开串口，关节角只在内存里更新")
            return self
        for path in (SDK_DIR / "fafu_robot_controller.py",
                     SDK_DIR / "fafu_motor.cp312-win_amd64.pyd"):
            if not path.is_file():
                raise RuntimeError(f"找不到 fafu_arm_sdk 文件：{path.name}")
        if str(SDK_DIR) not in sys.path:
            sys.path.insert(0, str(SDK_DIR))
        from fafu_robot_controller import FafuRobotController

        port = self.config["arm"].get("serial_port", "auto")
        self.hw = FafuRobotController(
            str(CONFIG), port=None if port == "auto" else port,
            has_gripper=True, gripper_motor_id=7, auto_enable=True,
        )
        self._q = [float(v) for v in self.hw.get_joint_values()]
        self._hold_q = list(self._q)
        self._start_servo()
        self.log("[arm] 实机关节用 servo_j 按整段数组连续下发")
        return self

    def _servo_options(self):
        from fafu_robot_controller import ServoOpts

        velocity = max(0.05, (self.speed / 100.0) * math.pi)
        return ServoOpts(
            watchdog_ms=250,
            max_vel=velocity,
            max_step_rad=max(0.05, velocity / SERVO_HZ * 2),
            rate_hz=SERVO_HZ,
            use_mit=False,
            lookahead_time=0.0,
        )

    def _servo_begin(self):
        if self.hw is None or self.hw.is_servoing:
            return
        self.hw.servo_start(self._servo_options())

    def _servo_finish(self):
        if self.hw is not None and self.hw.is_servoing:
            self.hw.servo_end("hold")

    def _send_servo(self, joints):
        command = np.clip(np.asarray(joints, dtype=float) + self._bias,
                          self.limits[:, 0], self.limits[:, 1])
        sent = self.hw.servo_j([float(v) for v in command])
        if sent:
            self._q = [float(v) for v in joints]
            self._hold_q = list(self._q)
            return
        reason = self.hw.servo_aborted_reason or "servo_j 没有发出去"
        raise RuntimeError(reason)

    def _start_servo(self):
        """Own the servo session on one thread and stream joint arrays from there."""
        if self.hw is None or (self._hold_thread is not None and self._hold_thread.is_alive()):
            return
        self._hold_stop.clear()
        self._hold_pause.clear()
        self._paused.clear()
        warned = False

        def loop():
            nonlocal warned
            period = 1.0 / SERVO_HZ
            while not self._hold_stop.is_set():
                if self._hold_pause.is_set():
                    try:
                        self._servo_finish()
                    except Exception as exc:
                        if not warned:
                            warned = True
                            self.log(f"[arm] 结束伺服失败：{exc}")
                    self._paused.set()
                    while self._hold_pause.is_set() and not self._hold_stop.is_set():
                        time.sleep(0.01)
                    continue
                try:
                    self._servo_begin()
                    jaw = self._jaw_cmd
                    if jaw is not None:
                        self._jaw_cmd = None
                        try:
                            # Only the servo owner may borrow the writer; the joints keep
                            # their servo hold instead of dropping out of it.
                            self.hw.gripper_control(jaw[0], effort=jaw[1], vel=jaw[2], block=False)
                        except Exception as exc:
                            self._jaw_error = exc
                        finally:
                            self._jaw_sent.set()
                    samples = self._stream
                    if samples:
                        self._stream = None
                        stop = self._stream_stop
                        try:
                            deadline = time.monotonic()
                            for joints in samples:
                                if self._hold_stop.is_set() or self._hold_pause.is_set():
                                    break
                                if stop is not None and stop.is_set():
                                    raise Stopped
                                deadline += period
                                self._send_servo(joints)
                                delay = deadline - time.monotonic()
                                if delay > 0:
                                    time.sleep(delay)
                            self._settle(samples[-1], stop, period)
                        except Exception as exc:
                            self._stream_error = exc
                        finally:
                            self._stream_done.set()
                        continue
                    if self._hold_q is not None:
                        self._send_servo(self._hold_q)
                except Exception as exc:
                    if not warned:
                        warned = True
                        self.log(f"[arm] 伺服发送失败，仍会重试：{exc}")
                time.sleep(period)
            try:
                self._servo_finish()
            except Exception:
                pass

        self._hold_thread = threading.Thread(target=loop, daemon=True, name="fafu-servo")
        self._hold_thread.start()

    def _pause_servo(self):
        if self._hold_thread is None:
            return
        self._hold_pause.set()
        if not self._paused.wait(2.0):
            self.log("[arm] 伺服线程没有按时停下来")

    def _resume_servo(self):
        self._paused.clear()
        self._hold_pause.clear()

    def _stop_hold(self):
        self._hold_stop.set()
        self._hold_pause.set()
        if self._hold_thread is not None and self._hold_thread.is_alive():
            self._hold_thread.join(timeout=2.0)
        self._hold_thread = None

    def close(self):
        self._stop_hold()
        if self.hw is not None:
            mode = self.config["arm"].get("release_on_close", "hold")
            with self._io:
                self.hw.close_connection(joint_release=mode, gripper_release=mode)
            self.hw = None

    def joints(self):
        if self.hw is not None and not self.hw.is_servoing:
            try:
                with self._io:
                    if self.hw is not None and not self.hw.is_servoing:
                        self._q = [float(v) for v in self.hw.get_joint_values(prefer_cache=False)]
            except Exception:
                pass
        return list(self._q)

    def release(self):
        """Motors off so a person can guide the arm by hand. It falls if nobody holds it."""
        if self.hw is None:
            return
        self._pause_servo()
        with self._io:
            self.hw.disable()

    def capture(self):
        """Read where the hand left the arm, enable, and hold exactly there."""
        if self.hw is None:
            return self.joints()
        q = list(self._q)
        try:
            with self._io:
                q = [float(v) for v in self.hw.get_joint_values(prefer_cache=False)]
        finally:
            with self._io:
                self.hw.enable()
            self._bias = np.zeros(6)
            self._q, self._hold_q = list(q), list(q)
            self._resume_servo()
        return list(q)

    def move(self, path, *, stop=None):
        """Follow joint points. The real arm receives one servo_j array, streamed without chunk gaps."""
        path = densify(self.joints(), path, math.radians(self.config["arm"]["path_step_deg"]))
        if not path:
            return self.joints()
        if self.hw is None:
            chunk = int(self.config["arm"]["chunk"])
            for start in range(0, len(path), chunk):
                if stop is not None and stop.is_set():
                    raise Stopped
                self._q = list(path[min(len(path), start + chunk) - 1])
                time.sleep(0.02)
            return list(self._q)
        samples = servo_samples(self.joints(), path, self.speed, SERVO_HZ)
        self._stream_error = None
        self._stream_stop = stop
        self._stream_done.clear()
        self._stream = samples
        while not self._stream_done.wait(0.2):
            if self._hold_thread is None or not self._hold_thread.is_alive():
                raise RuntimeError("伺服线程已退出，关节数组没有发完")
        error = self._stream_error
        if error is not None:
            raise error
        return list(self._q)

    def _settle(self, target, stop, period):
        """Keep streaming the final joint array until the arm is within arrive_tolerance."""
        target = [float(v) for v in target]
        arm = self.config["arm"]
        tolerance = float(arm["arrive_tolerance"])
        compensate = bool(arm.get("sag_compensation", False))
        fine = math.radians(float(arm.get("sag_settle_deg", 0.5)))
        limit = math.radians(float(arm.get("sag_max_deg", 6.0)))
        corrections = int(arm.get("sag_corrections", 4)) if compensate else 0
        began = time.monotonic()
        deadline = began + 45.0
        # A joint held against gravity can stop just outside the tolerance and never
        # close the gap; once nothing has moved for STILL_S, waiting longer changes nothing.
        still_q, still_since = None, began
        while not self._hold_stop.is_set() and not self._hold_pause.is_set():
            if stop is not None and stop.is_set():
                raise Stopped
            self._send_servo(target)
            q = [float(v) for v in self.hw.get_joint_values(prefer_cache=True)]
            now = time.monotonic()
            if still_q is None or max(abs(a - b) for a, b in zip(q, still_q)) > STILL_RAD:
                still_q, still_since = q, now
            errors = [abs(a - b) for a, b in zip(q, target)]
            still = now - still_since >= STILL_S
            if still and corrections > 0 and max(errors) > fine:
                # The servo holds the command but gravity keeps the joint short of it:
                # command past the target by the gap that is left.
                corrections -= 1
                self._bias = np.clip(self._bias + np.subtract(target, q), -limit, limit)
                still_q, still_since = None, now
                time.sleep(period)
                continue
            arrived = max(errors) <= (fine if compensate else tolerance)
            if arrived or still or now >= deadline:
                self._q = q
                self._hold_q = list(target)
                worst = int(np.argmax(errors))
                label = "到位" if arrived else "停稳但有偏差" if still else "到位超时"
                extra = ""
                if compensate:
                    extra = "，补偿(度) " + str(np.round(np.degrees(self._bias), 2).tolist())
                self.log(f"[arm] {label}：等待 {now - began:.1f} s，最大偏差 J{worst + 1} "
                         f"{math.degrees(errors[worst]):.2f}°{extra}")
                return
            time.sleep(period)

    def _angle(self, width):
        """Opening 0 is shut, open_m is fully open. The low gripper limit is shut."""
        t = min(1.0, max(0.0, float(width) / float(self.config["gripper"]["open_m"])))
        low, high = self.gripper_limits
        return low + (high - low) * t

    def _jaw(self, angle, effort, vel):
        """Hand one gripper target to the servo thread, which keeps the joints held."""
        if self._hold_thread is None or not self._hold_thread.is_alive():
            raise RuntimeError("伺服线程已退出，夹爪指令发不出去")
        self._jaw_error = None
        self._jaw_sent.clear()
        self._jaw_cmd = (float(angle), int(effort), float(vel))
        if not self._jaw_sent.wait(2.0):
            raise RuntimeError("夹爪指令没有在 2 秒内发出")
        if self._jaw_error is not None:
            raise self._jaw_error

    def open(self, width=None):
        width = float(self.config["gripper"]["open_m"] if width is None else width)
        if self.hw is not None:
            angle = self._angle(width)
            self._jaw(angle, 80, self.hw._GRIPPER_VEL_DEFAULT)
            self.hw._wait_until_gripper_done(angle, timeout=8.0)
        self.width = width

    def grasp(self):
        """Close until the torque threshold. Returns whether something is between the jaws.

        Same command and contact test as the SDK's grasp(), but sent through the servo
        session: ending that session for the gripper let the arm sag and catch itself.
        """
        if self.hw is None:
            self.width = 0.0
            return True
        grip = self.config["gripper"]
        target = math.radians(float(grip["close_deg"]))
        self._jaw(target, int(grip["effort"]), self.hw._GRASP_VEL_DEFAULT)
        result = self.hw._wait_until_gripper_done(
            target, timeout=5.0, effort_threshold=int(grip["force"]),
            min_progress_rad=math.radians(3.0),
        )
        self.width = 0.0
        return bool(result.grasped)

    def estop(self):
        """Ctrl+C only. A planning failure must never come here: the arm would drop."""
        self._stop_hold()
        if self.hw is not None:
            with self._io:
                self.hw.emergency_stop()
