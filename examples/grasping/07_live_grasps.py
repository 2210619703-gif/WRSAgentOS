"""实时查看 GraspNet：左边实时 RGB，右边最近一次推理的原图、分割、检测框和抓取候选。

另开一个三维窗口：物体为绿色点，承托面为深蓝色点，其余为浅色点。
全部候选画成 U 形夹爪，颜色按分数从蓝（低）到红（高），最高分最粗。
开口超限或不在目标上时仍显示，橙色线条表示不会执行。

只读，不提交任务；候选来自 06、fafu 实机的 pick 流程或任何 infer_grasps。Q/Esc 退出。
候选投影：绿色最优，黄色其次；横线是两指张开宽度，竖线沿接近方向到指尖。
fafu 实机规划完 pick 后，两个窗口改画最终选中的那个抓取（品红粗线，可能是前伸候选），
其余 GraspNet 候选变成灰色细线。
"""

import asyncio
import contextlib
import time
import traceback

import cv2
import numpy as np

from examples._session import use_local_token
from wrs_agent import System
from wrs_agent.errors import AgentError
from wrs_agent.nodes.camera.client import CameraClient
from wrs_agent.nodes.grasp.data import GraspCandidate, GraspPreview, read_preview

ENDPOINT = "tcp/127.0.0.1:7451"
ENV_ID = "voice-goal"
SESSION = "voice"
GRASP_NODE = "graspnet"
ROBOT_NODE = "wrs"
SHOWN = 8
WINDOW = "Live RGB + GraspNet - Q / Esc to exit"
CHOSEN_BGR = (255, 0, 255)
CHOSEN_RGB = (1.0, 0.0, 1.0)


def project(points, calibration):
    """Project camera-optical XYZ points onto the RGB image using its intrinsics."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    z = points[:, 2]
    safe_z = np.where(z > 1e-6, z, np.nan)
    u = calibration.fx * points[:, 0] / safe_z + calibration.cx
    v = calibration.fy * points[:, 1] / safe_z + calibration.cy
    uv = np.stack((u, v), axis=1)
    uv[~np.isfinite(uv)] = -1
    return np.rint(uv).astype(int)


def _draw_jaw(frame, candidate, calibration, color, thickness):
    rotation = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)
    center = np.asarray(candidate.translation, dtype=float).reshape(3)
    approach, closing = rotation[:, 0], rotation[:, 1]
    half = closing * float(candidate.width_m) / 2.0
    finger_depth = approach * float(candidate.depth_m)
    left, right = center - half, center + half
    p_left, p_right, p_left_tip, p_right_tip, p_center, p_tail = project(
        [left, right, left + finger_depth, right + finger_depth, center, center - approach * 0.04],
        calibration,
    )
    cv2.line(frame, tuple(p_left), tuple(p_right), color, thickness, cv2.LINE_AA)
    cv2.line(frame, tuple(p_left), tuple(p_left_tip), color, thickness, cv2.LINE_AA)
    cv2.line(frame, tuple(p_right), tuple(p_right_tip), color, thickness, cv2.LINE_AA)
    cv2.line(frame, tuple(p_center), tuple(p_tail), color, thickness, cv2.LINE_AA)


def draw_chosen(data, chosen):
    """The grasp the robot planned with, bold, over the other candidates in grey."""
    label, candidate = chosen
    segment = data.segment
    observation = segment.info.observation
    frame = cv2.cvtColor(segment.arrays["rgb"], cv2.COLOR_RGB2BGR)
    mask = np.asarray(segment.mask, dtype=bool)
    frame[mask] = (frame[mask] * .55 + np.array([100, 220, 40]) * .45).astype(np.uint8)
    if segment.info.location is not None:
        x1, y1, x2, y2 = map(int, segment.info.location.object.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 170, 255), 2)
    for other in sorted(data.info.candidates, key=lambda c: -c.score)[:SHOWN]:
        _draw_jaw(frame, other, observation.calibration, (150, 150, 150), 1)
    _draw_jaw(frame, candidate, observation.calibration, CHOSEN_BGR, 3)
    # OpenCV text has no CJK glyphs.
    source = "forward" if "前伸" in label else "GraspNet"
    lines = [f"target {segment.info.target}  chosen {label.split()[0]} {source}",
             f"chosen score {candidate.score:.3f}  width {candidate.width_m * 1000:.0f} mm",
             f"task {data.info.owner.task_id[:12]}  obs {observation.observation_id[-10:]}"]
    return frame, lines, observation.stream_id


def draw_grasps(data, *, executable=True):
    """Draw grasp axes on the exact RGB frame used for inference.

    GraspNet translation and rotation are assumed to be in the camera optical
    frame, matching the XYZ point cloud. The center marker and mask-hit status
    are diagnostic; they help distinguish bad network poses from frame mismatch.
    """
    segment = data.segment
    observation = segment.info.observation
    frame = cv2.cvtColor(segment.arrays["rgb"], cv2.COLOR_RGB2BGR)
    mask = np.asarray(segment.mask, dtype=bool)
    if mask.shape != frame.shape[:2]:
        raise ValueError(
            f"mask/RGB shape mismatch: mask={mask.shape}, rgb={frame.shape[:2]}"
        )

    frame[mask] = (frame[mask] * .55 + np.array([100, 220, 40]) * .45).astype(np.uint8)
    if segment.info.location is not None:
        x1, y1, x2, y2 = map(int, segment.info.location.object.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 170, 255), 2)

    ranked = sorted(data.info.candidates, key=lambda c: -c.score)[:SHOWN]
    best_diagnostic = ""
    h, w = frame.shape[:2]
    print("\n========== Grasp Projection Debug ==========")
    print("RGB尺寸:", w, h)

    cal = observation.calibration

    print("fx:", cal.fx)
    print("fy:", cal.fy)
    print("cx:", cal.cx)
    print("cy:", cal.cy)

    print("Mask尺寸:", mask.shape)

    if ranked:
        best = ranked[0]
        best_rotation = np.asarray(best.rotation, dtype=float).reshape(3, 3)
        print("最高分候选 score:", float(best.score))
        print("最高分候选宽度(mm):", float(best.width_m) * 1000.0)
        print("最高分候选深度(m):", float(best.depth_m))
        print("最高分候选抓取中心XYZ(m):", np.asarray(best.translation).tolist())
        print("最高分候选旋转矩阵:")
        print(best_rotation)
        print("旋转矩阵正交误差:", float(np.linalg.norm(best_rotation.T @ best_rotation - np.eye(3))))
        print("旋转矩阵行列式:", float(np.linalg.det(best_rotation)))
    else:
        print("没有抓取候选")

    print("============================================")
    
    for rank, candidate in reversed(list(enumerate(ranked))):
        rotation = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)
        center = np.asarray(candidate.translation, dtype=float).reshape(3)

        # GraspNet Baseline convention: rotation columns are grasp-frame axes.
        # Keep this as a visualization assumption; do not use this overlay alone
        # to command the robot before verifying the robot TCP/tool convention.
        approach = rotation[:, 0]
        closing = rotation[:, 1]
        half = closing * float(candidate.width_m) / 2.0
        finger_depth = approach * float(candidate.depth_m)
        left, right = center - half, center + half
        left_tip, right_tip = left + finger_depth, right + finger_depth
        tail = center - approach * 0.04

        p_left, p_right, p_left_tip, p_right_tip, p_center, p_tail = project(
            [left, right, left_tip, right_tip, center, tail],
            observation.calibration,
        )

        # Keep colors semantically distinct: width axis, finger approach, center.
        base_color = ((0, 140, 255) if not executable else
                      (0, 255, 0) if rank == 0 else
                      (0, 220, 255) if rank < 3 else (160, 160, 160))
        thickness = 3 if rank == 0 else 1
        cv2.line(frame, tuple(p_left), tuple(p_right), (255, 180, 0), thickness, cv2.LINE_AA)
        cv2.line(frame, tuple(p_left), tuple(p_left_tip), base_color, thickness, cv2.LINE_AA)
        cv2.line(frame, tuple(p_right), tuple(p_right_tip), base_color, thickness, cv2.LINE_AA)
        cv2.line(frame, tuple(p_center), tuple(p_tail), (0, 220, 255), thickness, cv2.LINE_AA)

        center_u, center_v = map(int, p_center)
        in_image = 0 <= center_u < w and 0 <= center_v < h
        mask_hit = bool(mask[center_v, center_u]) if in_image else False
        if in_image:
            cv2.circle(frame, (center_u, center_v), 5, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, f"C{rank + 1}", (center_u + 6, center_v - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1, cv2.LINE_AA)
        if rank == 0:
            best_diagnostic = (
                f"best center uv=({center_u},{center_v}) mask_hit={int(mask_hit)} "
                f"z={center[2]:.3f}m w={candidate.width_m * 1000:.0f}mm "
                f"detR={np.linalg.det(rotation):.2f}"
            )

    if not ranked:
        lines = [f"target {segment.info.target}  candidates 0", "No grasp candidates"]
    else:
        best = ranked[0]
        lines = [f"target {segment.info.target}  candidates {len(data.info.candidates)}",
                 f"best score {best.score:.3f}  width {best.width_m * 1000:.0f} mm  "
                 f"z {best.translation[2]:.3f} m",
                 best_diagnostic,
                 f"task {data.info.owner.task_id[:12]}  obs {observation.observation_id[-10:]}"]
    return frame, lines, observation.stream_id


async def read_chosen(system, candidate_set_id):
    """The robot's planned grasp for this candidate set, or None before pick has planned."""
    try:
        try:
            transport = system.registry.transport(ROBOT_NODE)
        except AgentError:
            await system.registry.refresh([ROBOT_NODE])
            transport = system.registry.transport(ROBOT_NODE)
        reply = await transport.request("request/pick/chosen", {}, timeout=0.5)
        if reply.get("candidate_set_id") != candidate_set_id:
            return None
        return reply["label"], GraspCandidate.model_validate(reply["candidate"])
    except (AgentError, TimeoutError, ValueError, KeyError):
        return None


async def read_latest(system, view):
    cached, data = None, None
    while True:
        try:
            transport = system.registry.transport(GRASP_NODE)
            latest = GraspPreview.model_validate(
                await transport.request("request/grasp/preview", {}, timeout=0.5))
            if data is None or data.info.candidate_set_id != latest.candidate_set_id:
                data, _ = await read_preview(transport, latest.candidate_set_id, latest.task_id)
            chosen = await read_chosen(system, latest.candidate_set_id)
            key = (latest.candidate_set_id, None if chosen is None else chosen[0])
            if cached != key:
                if chosen is not None:
                    frame, lines, stream = draw_chosen(data, chosen)
                else:
                    frame, lines, stream = draw_grasps(data, executable=not latest.note)
                    if latest.note:
                        lines.insert(0, latest.note)
                cached = key
                view.update(frame=frame, lines=lines, stream=stream, scene=data, scene_id=cached,
                            executable=not latest.note, chosen=chosen)
            view.update(age=latest.age_s, reason="")
        except AgentError as exc:
            view.update(reason="no grasps yet" if exc.code == "grasp_not_available" else exc.code)
        except TimeoutError:
            view.update(reason="graspnet unavailable / start 04_start_graspnet")
        except ValueError:
            view.update(reason="invalid grasp packet")
        await asyncio.sleep(0.3)


def _plot_xyz(points):
    """Camera optical x right, y down, z forward becomes a view with image-up upward."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.stack((points[:, 0], points[:, 2], -points[:, 1]), axis=1)


def _cloud_sample(points, mask, *, radius=0.16):
    """Object in green, the surface under it in dark blue, the rest pale."""
    valid = np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0.05) & (points[:, :, 2] < 1.5)
    obj = valid & mask
    bg = valid & ~mask
    obj_i = np.flatnonzero(obj.ravel())
    bg_i = np.flatnonzero(bg.ravel())
    if len(obj_i):
        obj_i = obj_i[::max(1, len(obj_i) // 4000)]
    if len(bg_i):
        bg_i = bg_i[::max(1, len(bg_i) // 8000)]
    chosen = np.concatenate((obj_i, bg_i)) if len(obj_i) or len(bg_i) else np.empty(0, np.int64)
    if not len(chosen):
        return np.zeros((0, 3)), np.zeros(0, np.uint8)
    flat = points.reshape(-1, 3)
    xyz = flat[chosen]
    on_object = np.concatenate((
        np.ones(len(obj_i), dtype=bool), np.zeros(len(bg_i), dtype=bool),
    ))
    if on_object.any():
        center = xyz[on_object].mean(axis=0)
        near = np.linalg.norm(xyz - center, axis=1) < radius
        xyz, on_object = xyz[near], on_object[near]
    # 0 rest, 1 support, 2 object. reshape keeps a single selected point at (1, 3).
    kind = np.zeros(len(xyz), np.uint8)
    kind[on_object] = 2
    if on_object.any():
        body = np.asarray(xyz[on_object], dtype=float).reshape(-1, 3)
        under = (
            ~on_object
            & (xyz[:, 1] > np.median(body[:, 1]) - 0.02)
            & (np.abs(xyz[:, 0] - np.median(body[:, 0])) < 0.18)
            & (np.abs(xyz[:, 2] - np.median(body[:, 2])) < 0.12)
        )
        kind[under] = 1
    return xyz, kind


DEPTH_BASE = 0.02  # Palm behind the grasp point, as graspnetAPI draws it.
TAIL = 0.04


def _gripper_segments(candidate):
    """U-shaped jaw and its tail in the camera frame. Column 0 approaches, column 1 closes."""
    rotation = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)
    center = np.asarray(candidate.translation, dtype=float).reshape(3)
    approach, closing = rotation[:, 0], rotation[:, 1]
    half = closing * float(candidate.width_m) / 2
    depth = max(float(candidate.depth_m), 0.01)
    palm = center - approach * DEPTH_BASE
    tip = center + approach * depth
    return (
        (palm - half, tip - half),
        (palm + half, tip + half),
        (palm - half, palm + half),
        (palm, palm - approach * TAIL),
    )


def _score_colors(scores):
    """Low score blue, high score red, scaled over the scores on screen."""
    from matplotlib import cm, colors

    scores = np.asarray(scores, dtype=float)
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-6:
        low, high = low - 0.5, high + 0.5
    norm = colors.Normalize(vmin=low, vmax=high)
    return cm.coolwarm(norm(scores)), norm


def _plot_jaw(ax, candidate, color, width, style, zorder):
    for start, stop in _gripper_segments(candidate):
        pa, pb = _plot_xyz(start)[0], _plot_xyz(stop)[0]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                color=color, linewidth=width, linestyle=style, zorder=zorder)


def draw_cloud(fig, ax, data, *, executable=True, chosen=None):
    """Point cloud plus every candidate jaw, coloured by score, or the robot's chosen jaw."""
    from matplotlib import cm

    segment = data.segment
    points = np.asarray(segment.arrays["points"])
    mask = np.asarray(segment.mask, dtype=bool)
    xyz, kind = _cloud_sample(points, mask)
    ax.clear()
    ax.set_axis_off()
    ax.set_facecolor("white")
    # Depth sorting would hide the jaws behind the dense cloud; jaws are always on top.
    ax.computed_zorder = False
    if len(xyz):
        shown = _plot_xyz(xyz)
        # One solid color per layer. An (N, 3) color array makes Tk's 3D scatter
        # index a single shared color with the point number and raise
        # "index 1 is out of bounds for axis 0 with size 1".
        for label, color in ((0, (0.82, 0.90, 0.84)),
                             (1, (0.05, 0.22, 0.38)),
                             (2, (0.15, 0.72, 0.28))):
            picked = shown[kind == label]
            if len(picked) == 0:
                continue
            ax.scatter(picked[:, 0], picked[:, 1], picked[:, 2], color=color, s=2,
                       depthshade=False, zorder=1)
        center = shown.mean(axis=0)
        reach = max(float(np.max(np.ptp(shown, axis=0))) / 2, 0.05)
        ax.set_xlim(center[0] - reach, center[0] + reach)
        ax.set_ylim(center[1] - reach, center[1] + reach)
        ax.set_zlim(center[2] - reach, center[2] + reach)
    ranked = sorted(data.info.candidates, key=lambda c: -c.score)
    norm = None
    if chosen is not None:
        for other in ranked:
            _plot_jaw(ax, other, (0.6, 0.6, 0.6), 0.8, "-", 5)
        _plot_jaw(ax, chosen[1], CHOSEN_RGB, 3.5, "-", 50)
    elif ranked:
        jaw_colors, norm = _score_colors([c.score for c in ranked])
        # Lowest first, so the best jaw is drawn on top.
        for rank in reversed(range(len(ranked))):
            width = 3.0 if rank == 0 else 1.4
            style = "-" if executable else "--"
            rgba = tuple(
                float(channel)
                for channel in np.asarray(jaw_colors[rank]).reshape(-1)[:4]
            )
            for start, stop in _gripper_segments(ranked[rank]):
                pa, pb = _plot_xyz(start)[0], _plot_xyz(stop)[0]
                if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                    continue
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                        color=rgba, linewidth=width, linestyle=style,
                        zorder=10 + len(ranked) - rank)
    for extra in list(fig.axes):
        if extra is not ax:
            extra.remove()
    if norm is not None:
        # A colorbar whose scale collapses to one sample indexes yscaled[1]
        # and raises the same "size 1" error. Keep two endpoints, on its own axes.
        mappable = cm.ScalarMappable(norm=norm, cmap=cm.coolwarm)
        mappable.set_array(np.array([norm.vmin, norm.vmax], dtype=float))
        cax = fig.add_axes([0.88, 0.16, 0.025, 0.68])
        bar = fig.colorbar(mappable, cax=cax)
        bar.set_label("分数（红高蓝低）")
    title = f"{segment.info.target}  候选 {len(ranked)}"
    if chosen is not None:
        title += f"  机械臂选中 {chosen[0]}（品红）  分数 {chosen[1].score:.3f}"
    elif ranked:
        title += f"  最高 {ranked[0].score:.3f}"
    if not executable and chosen is None:
        title += "  （虚线：只显示，不会执行）"
    ax.set_title(title)
    ax.view_init(elev=22, azim=-68)


class CloudView:
    """Oblique point cloud with wireframe jaws. Drag the view to turn it."""

    def __init__(self):
        self.plt = None
        self.fig = None
        self.ax = None
        self.shown = None
        self.failed = False

    def _open(self):
        import matplotlib
        matplotlib.use("TkAgg", force=False)
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.ion()
        self.plt = plt
        self.fig = plt.figure("GraspNet 点云", figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.fig.patch.set_facecolor("white")
        try:
            self.fig.canvas.manager.set_window_title("GraspNet 点云")
        except AttributeError:
            pass

    def update(self, key, data, executable=True, chosen=None):
        if self.failed:
            return
        try:
            if self.fig is None:
                self._open()
        except Exception as exc:
            self.failed = True
            print(f"三维点云窗口不可用：{exc}", flush=True)
            traceback.print_exc()
            return
        if key is not None and key != self.shown and data is not None:
            try:
                draw_cloud(self.fig, self.ax, data, executable=executable, chosen=chosen)
                self.fig.canvas.draw_idle()
            except Exception as exc:
                # One bad frame used to latch failed=True for the rest of the process.
                print(f"三维点云这一帧没画成：{exc}", flush=True)
                traceback.print_exc()
            self.shown = key
        try:
            if self.fig is not None:
                self.plt.pause(0.001)
        except Exception as exc:
            self.failed = True
            print(f"三维点云窗口不可用：{exc}", flush=True)
            traceback.print_exc()

    def close(self):
        if self.plt is not None and self.fig is not None:
            self.plt.close(self.fig)


def compose(live, view):
    height, width = live.shape[:2]
    right = view["frame"]
    panel = (np.zeros((height, width, 3), np.uint8) if right is None
             else cv2.resize(right, (width, height)))
    canvas = np.zeros((height + 80, width * 2, 3), np.uint8)
    canvas[:height, :width], canvas[:height, width:] = live, panel
    lines = list(view["lines"]) if right is not None else []
    if right is not None:
        lines.append(f"age {view['age']:.1f} s")
    if view["reason"]:
        lines.append(view["reason"])
    for index, line in enumerate(lines[:4]):
        cv2.putText(canvas, line, (width + 10, height + 18 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "live RGB", (10, height + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


async def main():
    use_local_token(SESSION)
    async with System.connect(ENDPOINT, env_id=ENV_ID) as system:
        await system.registry.wait_for("camera")
        camera = CameraClient(system.registry.transport("camera"))
        with contextlib.suppress(TimeoutError, AgentError):
            await system.registry.wait_for(GRASP_NODE, timeout=2.0)
        view = {"frame": None, "lines": [], "stream": None, "age": 0.0,
                "reason": "waiting for graspnet", "scene": None, "scene_id": None,
                "executable": True, "chosen": None}
        cloud = CloudView()
        reader = asyncio.create_task(read_latest(system, view))
        live, received = None, 0.0
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            while True:
                try:
                    _, arrays, _ = await camera.read(components=("rgb",), max_age_s=1.0)
                    live = cv2.cvtColor(arrays["rgb"], cv2.COLOR_RGB2BGR)
                    received = time.monotonic()
                except (AgentError, TimeoutError):
                    pass
                if live is None or time.monotonic() - received > 1.0:
                    frame = np.zeros((480, 848, 3), np.uint8)
                    cv2.putText(frame, "waiting for camera", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2, cv2.LINE_AA)
                else:
                    frame = live
                cv2.imshow(WINDOW, compose(frame, view))
                cloud.update(view["scene_id"], view["scene"], view["executable"], view["chosen"])
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                await asyncio.sleep(0.03)
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader
            cloud.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
