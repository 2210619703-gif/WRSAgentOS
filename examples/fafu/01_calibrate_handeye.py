"""眼在手上标定。写法对齐竞赛 demo/hand_eye_calib.py。

相机装在法兰上。产物是 4x4 的 T_flange_cam：

    世界点 = FK(当前关节的法兰) @ T_flange_cam @ 相机点

仿真里画机械臂，把点云按当前矩阵变到世界系，键盘推到和模型重合。
必须连真机读关节角。先关掉 grasping/01 和 fafu/03，它们占着摄像头和串口。
电机会松开，先托住机械臂。

    python -X utf8 -m examples.fafu.01_calibrate_handeye

按键：
    w/s a/d q/e   点云沿世界 X/Y/Z 平移
    z/x c/v b/n   绕世界 X/Y/Z 转（相机位置不动）
    f             自动贴桌面
    1/2 3/4       平移、旋转步长 减半/加倍
    p             保存
    r             回到进入时的矩阵
    8             打印当前关节角
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from wrs_agent.nodes.fafu import handeye

ROOT = Path(__file__).resolve().parents[2]
WRS = ROOT / "wrs-competition"
OUT = ROOT / "wrs_agent" / "assets" / "fafu" / "handeye_eye_in_hand.json"
SEED = Path(r"F:\_ref\wrs-competition\demo\handeye_eye_in_hand.json")
CFG = ROOT / "fafu_arm_sdk" / "fafu_robot_python" / "robot.cfg"
LINK6_MESH = ROOT / "wrs_agent" / "assets" / "fafu" / "meshes_v2" / "link6.STL"
# 竞赛法兰系 = URDF link6 系绕 Y 转 +90°，所以 T_link6_cam = RY @ T_flange_cam。
RY = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)

MOVE_STEP_M = 0.002
ROT_STEP_RAD = np.radians(1.0)
PCD_STRIDE = 4
MAX_DEPTH_M = 1.2
DESK_BAND_M = 0.05
RBT_SYNC_S = 0.2
# 只用于画出仿真夹爪。PantheraHTSglArm 的 jaw_range 上限是 0.055，再大就会拒绝。
# 实机开度不参与手眼矩阵。
JAW_OPEN = 0.055
SHOWN = {
    "x": (-0.40, 1.20),
    "y": (-1.00, 1.00),
    "z": (-0.20, 0.80),
}


def log(msg):
    print(msg, flush=True)


def rotmat_from_axangle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    kx, ky, kz = axis / n
    k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def transform_points(mat, pts):
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    ones = np.ones((len(pts), 1), dtype=float)
    return (np.asarray(mat, dtype=float) @ np.hstack((pts, ones)).T).T[:, :3]


def fit_desk_plane(points_world):
    pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 80:
        return None, None
    z = pts[:, 2]
    lo, hi = float(np.percentile(z, 5)), float(np.percentile(z, 95))
    if hi - lo < 1e-4:
        return None, None
    hist, edges = np.histogram(z, bins=40, range=(lo, hi))
    peak = int(np.argmax(hist))
    z0 = 0.5 * (edges[peak] + edges[peak + 1])
    band = pts[np.abs(pts[:, 2] - z0) < DESK_BAND_M]
    if len(band) < 50:
        band = pts
    center = band.mean(axis=0)
    _, _, vh = np.linalg.svd(band - center, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    return normal, center


def load_matrix(path):
    with Path(path).open(encoding="utf-8") as source:
        data = json.load(source)
    mat = data.get("affine_mat", data.get("t_ec", data.get("matrix")))
    if mat is None:
        raise ValueError(f"{path} 里没有 affine_mat")
    mat = np.asarray(mat, dtype=float)
    if mat.shape != (4, 4):
        raise ValueError(f"{path} 不是 4x4")
    return mat


def save_matrix(mat, path, *, node=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "eye_in_hand",
        "affine_mat": np.asarray(mat, dtype=float).tolist(),
        "note": "T_flange_cam 法兰→相机。世界点 = FK(法兰) @ T_flange_cam @ 相机点",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # fafu/03 只读 handeye.json（link6→相机）。只在按 p 时换算写入，
    # 微调中途的自动保存不会动节点正在用的矩阵。
    if node:
        handeye.save(RY @ np.asarray(mat, dtype=float), method="panda_flange_to_link6")
    return path


def show_v2_hand(robot):
    """画新臂 link6（带夹爪和相机支架），代替竞赛模型里的旧夹爪。"""
    import wrs.basis.robot_math as rm
    import wrs.modeling.collision_model as mcm

    link6 = robot.manipulator.jlc.jnts[5].lnk
    # 竞赛模型的 link6 坐标系 = URDF link6 · R_y(+90°)；网格是 URDF link6 系。
    link6.loc_rotmat = rm.rotmat_from_euler(0.0, -np.pi / 2.0, 0.0)
    link6.cmodel = mcm.CollisionModel(str(LINK6_MESH))
    link6.cmodel.rgba = np.array([0.35, 0.35, 0.35, 1.0])


def describe(mat):
    t = np.asarray(mat, dtype=float)[:3, 3]
    return f"平移 [{t[0] * 1000:.1f}, {t[1] * 1000:.1f}, {t[2] * 1000:.1f}] mm"


class EyeInHandCalib:
    def __init__(self, base, robot, camera, init_mat, *, out_path, joint_source, jaw_width, autosave):
        self.base = base
        self.robot = robot
        self.camera = camera
        self.mat = np.asarray(init_mat, dtype=float).copy()
        self.mat0 = self.mat.copy()
        self.out_path = out_path
        self.joint_source = joint_source
        self.jaw_width = float(jaw_width)
        self.autosave = bool(autosave)
        self.move_step = MOVE_STEP_M
        self.rot_step = ROT_STEP_RAD
        self._node_pcd = None
        self._node_rbt = None
        self._pcd_cam = None
        self._pcd_rgb = None
        self._last_conf = None
        self._dirty = True
        self._held = {}
        self._bind_keys()
        self._redraw_robot()
        base.taskMgr.doMethodLater(0.5, self._task_grab, "grab frame")
        base.taskMgr.add(self._task_adjust, "adjust calib")
        base.taskMgr.doMethodLater(RBT_SYNC_S, self._task_sync_rbt, "sync rbt")

    def _flange_homomat(self):
        from wrs.basis.robot_math import homomat_from_posrot

        pos = np.asarray(self.robot.manipulator.gl_flange_pos, dtype=float)
        rot = np.asarray(self.robot.manipulator.gl_flange_rotmat, dtype=float)
        return homomat_from_posrot(pos, rot)

    def _w2c(self):
        return self._flange_homomat() @ self.mat

    def _bind_keys(self):
        for key in "wsadqezxcvbn":
            self._held[key] = False
            self.base.inputmgr.keymap.setdefault(key, False)
            self.base.inputmgr.accept(key, self._set_key, [key, True])
            self.base.inputmgr.accept(f"{key}-up", self._set_key, [key, False])
        self.base.inputmgr.accept("f", self._seat_to_desk)
        self.base.inputmgr.accept("p", self._save)
        self.base.inputmgr.accept("r", self._reset)
        self.base.inputmgr.accept("1", self._scale_move, [0.5])
        self.base.inputmgr.accept("2", self._scale_move, [2.0])
        self.base.inputmgr.accept("3", self._scale_rot, [0.5])
        self.base.inputmgr.accept("4", self._scale_rot, [2.0])
        self.base.inputmgr.accept("8", self._print_joints)
        self.base.inputmgr.accept("escape", self._quit)

    def _set_key(self, key, down):
        self._held[key] = down

    def _quit(self):
        self.base.taskMgr.stop()
        self.base.userExit()

    def _scale_move(self, factor):
        self.move_step = float(np.clip(self.move_step * factor, 1e-4, 0.05))
        log(f"[calib] 平移步长 {self.move_step * 1000:.2f} mm")

    def _scale_rot(self, factor):
        self.rot_step = float(np.clip(self.rot_step * factor, np.radians(0.05), np.radians(15)))
        log(f"[calib] 旋转步长 {np.degrees(self.rot_step):.2f}°")

    def _reset(self):
        self.mat = self.mat0.copy()
        self._dirty = True
        if self.autosave:
            save_matrix(self.mat, self.out_path)
        log("[calib] 已回到进入时的矩阵")

    def _save(self):
        path = save_matrix(self.mat, self.out_path, node=True)
        log(f"[calib] 已保存 -> {path}，并换算写入 {handeye.PATH}")
        log(f"[calib] {describe(self.mat)}")

    def _print_joints(self):
        q = np.asarray(self.joint_source(), dtype=float)
        deg = np.degrees(q)
        log("[calib] 关节角(度) " + " ".join(f"{v:.2f}" for v in deg))

    def _translate(self, axis_world, amount):
        delta = np.eye(4)
        delta[:3, 3] = np.asarray(axis_world, dtype=float) * float(amount)
        w2r = self._flange_homomat()
        self.mat = np.linalg.inv(w2r) @ delta @ w2r @ self.mat

    def _rotate(self, axis_world, angle):
        w2r = self._flange_homomat()
        w2c = w2r @ self.mat
        w2c[:3, :3] = rotmat_from_axangle(axis_world, angle) @ w2c[:3, :3]
        self.mat = np.linalg.inv(w2r) @ w2c

    def _seat_to_desk(self):
        if self._pcd_cam is None:
            log("[calib] 还没拿到点云")
            return
        w2c = self._w2c()
        dist = np.linalg.norm(self._pcd_cam, axis=1)
        keep = np.isfinite(self._pcd_cam).all(axis=1) & (dist > 1e-6) & (dist < MAX_DEPTH_M)
        if not keep.any():
            log("[calib] 有效点太少")
            return
        world = transform_points(w2c, self._pcd_cam[keep])
        normal, centroid = fit_desk_plane(world)
        if normal is None:
            log("[calib] 点云太少或没有明显平面，贴桌面失败")
            return
        z_axis = np.array([0.0, 0.0, 1.0])
        axis = np.cross(normal, z_axis)
        angle = float(np.arccos(np.clip(float(np.dot(normal, z_axis)), -1.0, 1.0)))
        if np.linalg.norm(axis) > 1e-9 and abs(angle) > 1e-6:
            turn = rotmat_from_axangle(axis, angle)
            w2c[:3, :3] = turn @ w2c[:3, :3]
            w2c[:3, 3] = centroid + turn @ (w2c[:3, 3] - centroid)
        world = transform_points(w2c, self._pcd_cam[keep])
        _normal, center = fit_desk_plane(world)
        dz = float(center[2] if center is not None else centroid[2])
        w2c[2, 3] -= dz
        self.mat = np.linalg.inv(self._flange_homomat()) @ w2c
        self._dirty = True
        if self.autosave:
            save_matrix(self.mat, self.out_path)
        log(f"[calib] 贴桌面：摆平 {np.degrees(angle):.2f}°，下压 {dz * 1000:+.1f} mm")

    def _task_adjust(self, task):
        moved = False
        axes = {
            "w": ((1, 0, 0), 1), "s": ((1, 0, 0), -1),
            "a": ((0, 1, 0), 1), "d": ((0, 1, 0), -1),
            "q": ((0, 0, 1), 1), "e": ((0, 0, 1), -1),
        }
        for key, (axis, sign) in axes.items():
            if self._held.get(key):
                self._translate(axis, sign * self.move_step)
                moved = True
        rots = {
            "z": ((1, 0, 0), 1), "x": ((1, 0, 0), -1),
            "c": ((0, 1, 0), 1), "v": ((0, 1, 0), -1),
            "b": ((0, 0, 1), 1), "n": ((0, 0, 1), -1),
        }
        for key, (axis, sign) in rots.items():
            if self._held.get(key):
                self._rotate(axis, sign * self.rot_step)
                moved = True
        if moved:
            self._dirty = True
            if self.autosave:
                save_matrix(self.mat, self.out_path)
        return task.again

    def _task_sync_rbt(self, task):
        try:
            conf = np.asarray(self.joint_source(), dtype=float).reshape(-1)[:6]
        except Exception as exc:
            log(f"[calib] 读真机关节角失败：{exc}")
            return task.again
        if self._last_conf is not None and np.allclose(conf, self._last_conf, atol=1e-4):
            return task.again
        try:
            self.robot.goto_given_conf(conf, ee_values=self.jaw_width)
        except Exception as exc:
            log(f"[calib] 同步仿真臂失败：{exc}")
            return task.again
        self._last_conf = conf
        self._dirty = True
        self._redraw_robot()
        return task.again

    def _task_grab(self, task):
        try:
            points, color, _, _ = self.camera.get_pcd_texture_depth()
            self._pcd_cam = np.asarray(points, dtype=float).reshape(-1, 3)[::PCD_STRIDE]
            rgb = np.asarray(color, dtype=float).reshape(-1, 3)[::PCD_STRIDE]
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            self._pcd_rgb = rgb[:, :3]
            self._dirty = True
        except Exception as exc:
            log(f"[calib] 取帧失败：{exc}")
        if self._dirty:
            self._redraw()
            self._dirty = False
        return task.again

    def _redraw_robot(self):
        if self._node_rbt is not None:
            self._node_rbt.detach()
        self._node_rbt = self.robot.manipulator.gen_meshmodel(alpha=0.55)
        self._node_rbt.attach_to(self.base)

    def _keep_mask(self, points):
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        dist = np.linalg.norm(pts, axis=1)
        keep = np.isfinite(pts).all(axis=1) & (dist > 1e-6) & (dist < MAX_DEPTH_M)
        if not keep.any():
            return keep
        world = transform_points(self._w2c(), pts)
        for axis, name in enumerate(("x", "y", "z")):
            lo, hi = SHOWN[name]
            keep &= (world[:, axis] >= lo) & (world[:, axis] <= hi)
        return keep

    def _redraw(self):
        import wrs.modeling.geometric_model as mgm

        if self._node_pcd is not None:
            self._node_pcd.detach()
            self._node_pcd = None
        if self._node_rbt is None:
            self._redraw_robot()
        if self._pcd_cam is None:
            return
        keep = self._keep_mask(self._pcd_cam)
        if not keep.any():
            return
        shown = transform_points(self._w2c(), self._pcd_cam)[keep]
        rgba = np.array([0.25, 0.85, 0.35, 1.0])
        if self._pcd_rgb is not None and len(self._pcd_rgb) == len(keep):
            rgb = np.clip(self._pcd_rgb[keep], 0.0, 1.0)
            rgba = np.hstack((rgb, np.ones((len(rgb), 1))))
        self._node_pcd = mgm.gen_pointcloud(shown, rgba=rgba)
        w2c = self._w2c()
        mgm.gen_frame(w2c[:3, 3], w2c[:3, :3], ax_length=0.08).attach_to(self._node_pcd)
        self._node_pcd.attach_to(self.base)


def _import_wrs():
    if not WRS.is_dir():
        raise SystemExit(f"找不到竞赛包：{WRS}")
    sys.path.insert(0, str(WRS))
    log("[calib] 正在加载竞赛 WRS…")
    import wrs.modeling.geometric_model as mgm
    import wrs.visualization.panda.world as wd
    from wrs.drivers.devices.realsense.realsense_d400s import RealSenseD405
    from wrs.robot_con.panthera_ht.fafu_robot_controller import FafuRobotController
    from wrs.robot_sim.robots.panthera_ht.panthera_ht_single_arm import PantheraHTSglArm
    return mgm, wd, RealSenseD405, FafuRobotController, PantheraHTSglArm


def main():
    log("[calib] 手眼标定启动")
    parser = argparse.ArgumentParser(description="眼在手上 D405 手眼标定（法兰→相机）")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--port", default=None)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--no-autosave", action="store_true")
    parser.add_argument("--from-seed", action="store_true",
                        help="从竞赛那台机器的标定开始，而不是节点当前的 handeye.json")
    parser.add_argument("--hold", action="store_true",
                        help="不松开电机，保持 fafu/03 退出时的姿态，在观察位原地标定")
    args = parser.parse_args()

    try:
        mgm, wd, RealSenseD405, FafuRobotController, PantheraHTSglArm = _import_wrs()
    except SystemExit:
        raise
    except Exception:
        log("[calib] 竞赛 WRS 加载失败，窗口不会打开：")
        log(traceback.format_exc())
        return 1

    out = Path(args.out)
    # 初值用节点正在用的 handeye.json：自动保存只写 out，中途推乱的矩阵不会成为下次的起点。
    # 竞赛标定是另一台机器的相机安装，只在 --from-seed 时用。
    if args.from_seed and SEED.is_file():
        init = load_matrix(SEED)
        log(f"[calib] 用竞赛标定 {SEED}")
    elif handeye.PATH.is_file():
        init = np.linalg.inv(RY) @ handeye.load()
        log(f"[calib] 从节点当前标定开始 {handeye.PATH}")
    elif SEED.is_file():
        init = load_matrix(SEED)
        log(f"[calib] 还没有节点标定，用竞赛标定 {SEED}")
    else:
        init = np.eye(4)
        log(f"[calib] 没有初值，从单位阵开始。保存到 {out}")
    log(f"[calib] {describe(init)}")

    # 这台 D405 的 848x480 只接受 30 fps。驱动里 mid 就是这个分辨率，high 是 1280x720。
    log("[calib] 正在打开 D405…")
    try:
        camera = RealSenseD405(resoultion="mid", device=args.serial)
    except Exception as exc:
        log(f"[calib] 相机打不开：{exc}")
        log("[calib] 先关掉 grasping/01，它占着这台摄像头。")
        return 1

    arm = None
    try:
        if not CFG.is_file():
            log(f"[calib] 找不到 {CFG}")
            return 1
        log("[calib] 正在连接机械臂。电机会松开，先用手托住。")
        arm = FafuRobotController(
            cfg_path=str(CFG),
            port=args.port,
            has_gripper=True,
            gripper_motor_id=7,
            auto_enable=False,
            auto_polling=True,
        )
        if args.hold:
            log("[calib] --hold：不松开电机，手臂保持当前姿态。")
        else:
            try:
                arm.disable()
            except Exception as exc:
                log(f"[calib] 松开电机失败，手臂可能仍有力矩：{exc}")
        q = np.asarray(arm.get_joint_values(), dtype=float).reshape(-1)[:6]
        log("[calib] 当前关节(度) " + " ".join(f"{v:.2f}" for v in np.degrees(q)))

        log("[calib] 正在打开三维窗口…")
        base = wd.World(cam_pos=np.array([1.6, -1.2, 1.0]), lookat_pos=np.array([0.3, 0.0, 0.05]))
        mgm.gen_frame(ax_length=0.20).attach_to(base)
        robot = PantheraHTSglArm(enable_cc=False)
        show_v2_hand(robot)
        robot.goto_given_conf(q, ee_values=JAW_OPEN)
        log(
            "[calib] 窗口已打开。点一下窗口再按键。\n"
            "[calib] f 贴桌面 → wasd/qe 平移 → zxcvbn 旋转 → p 保存\n"
            "[calib] 1/2 平移步长，3/4 旋转步长，r 回到初值，8 打印关节角，Esc 退出"
        )
        if not args.no_autosave:
            log(f"[calib] 每次微调写入 {out}；按 p 才换算写入节点用的 {handeye.PATH}")
        EyeInHandCalib(
            base, robot, camera, init,
            out_path=out,
            joint_source=arm.get_joint_values,
            jaw_width=JAW_OPEN,
            autosave=not args.no_autosave,
        )
        base.run()
    finally:
        try:
            camera.stop()
        except Exception:
            pass
        if arm is not None:
            try:
                arm.close_connection(joint_release="hold", gripper_release="hold")
                log("[calib] 电机已改为保持，串口已关闭。")
            except Exception as exc:
                log(f"[calib] 断开机械臂失败：{exc}")
    log(f"[calib] 结束。矩阵在 {out}")
    log(f"[calib] 这是法兰→相机。FAFU 节点读的 {handeye.PATH.name} 只在按 p 时更新。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
