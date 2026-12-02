"""在观察位把桌面拉平：和标定窗口的 f 键同一做法，但用节点当前的关节角。

机械臂不动。需要 00 Router、grasping/01 相机、fafu/03 机械臂节点在运行，
并且手臂已经停在观察位、相机能看到大片桌面（网页发“观察一下桌面”）。

    python -X utf8 -m examples.fafu.06_level_table          # 只看偏差，不写
    python -X utf8 -m examples.fafu.06_level_table --write  # 写入 handeye.json，旧文件带时间戳备份

桌面只约束高度和倾斜：修正后观察位看到的高度对了，物体的前后左右仍沿用原标定。
写入后重启 fafu/03 才生效。
"""

import argparse
import asyncio
import json
import shutil
import time

import numpy as np

from examples._session import use_local_token
from wrs_agent import System
from wrs_agent.env.fafu_backend import FafuModel
from wrs_agent.nodes.camera.client import CameraClient
from wrs_agent.nodes.fafu import handeye

ENDPOINT = "tcp/127.0.0.1:7451"
ENV_ID = "voice-goal"
SESSION = "voice"
# 竞赛法兰系 = URDF link6 系绕 Y 转 +90°，所以 T_link6_cam = RY @ T_flange_cam。
RY = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
FLANGE_PATH = handeye.PATH.with_name("handeye_eye_in_hand.json")
# 少于这个占比，最大平面多半不是桌面（手臂没在观察位，或桌面被挡）。
MIN_SHARE = 0.25


def axangle(axis, angle):
    kx, ky, kz = axis / np.linalg.norm(axis)
    k = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def largest_plane(points, rng):
    best, count = None, 0
    for _ in range(600):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inliers = np.abs((points - a) @ n) < 0.006
        if inliers.sum() > count:
            best, count = inliers, int(inliers.sum())
    on = points[best]
    center = on.mean(axis=0)
    _, _, vh = np.linalg.svd(on - center, full_matrices=False)
    return vh[-1] * np.sign(vh[-1][2]), center, count / len(points)


async def grab():
    use_local_token(SESSION)
    async with System.connect(ENDPOINT, env_id=ENV_ID) as system:
        await system.registry.wait_for("wrs", timeout=5)
        await system.registry.wait_for("camera", timeout=5)
        snapshot = await system.snapshot()
        q = np.asarray(snapshot.data.robot.kinematics.qs, dtype=float)
        _, arrays, _ = await CameraClient(system.registry.transport("camera")).read(
            components=("points",), max_age_s=1.0)
    return q, arrays["points"]


def main():
    parser = argparse.ArgumentParser(description="观察位桌面拉平，修正 handeye.json 的高度和倾斜")
    parser.add_argument("--write", action="store_true", help="写入 handeye.json")
    args = parser.parse_args()

    q, points = asyncio.run(grab())
    print("关节(度)", np.round(np.degrees(q), 2).tolist())
    model = FafuModel()
    model.apply(q)
    link6 = np.asarray(next(l for l in model.robot.runtime_lnks if l.name == "link6").tf, dtype=float)
    old = handeye.load()
    rng = np.random.default_rng(0)
    pts = points.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.05) & (pts[:, 2] < 1.0)]
    pts = pts[rng.choice(len(pts), min(40000, len(pts)), replace=False)]

    normal, center, share = largest_plane(pts, rng)
    up = normal * -np.sign(normal @ -center)
    w2c = link6 @ old
    print(f"相机实测：离桌面 {abs(center @ normal):.3f} m，视线朝下 "
          f"{np.degrees(np.arcsin(abs(float(up[2])))):.1f}°（最大平面占 {share:.0%}）")
    print(f"模型计算：离桌面 {w2c[2, 3]:.3f} m，视线朝下 "
          f"{np.degrees(np.arcsin(-float(w2c[2, 2]))):.1f}°")
    if share < MIN_SHARE:
        raise SystemExit("最大平面占比太低，相机多半没看到桌面。先让手臂停在观察位。")

    normal, center, _ = largest_plane(handeye.transform(w2c, pts), rng)
    angle = float(np.arccos(np.clip(normal[2], -1, 1)))
    print(f"修正前：桌面高度 {center[2]:+.3f} m，倾斜 {np.degrees(angle):.1f}°")
    if np.degrees(angle) > 1e-3:
        turn = axangle(np.cross(normal, [0, 0, 1]), angle)
        w2c[:3, :3] = turn @ w2c[:3, :3]
        w2c[:3, 3] = center + turn @ (w2c[:3, 3] - center)
    _, center, _ = largest_plane(handeye.transform(w2c, pts), rng)
    w2c[2, 3] -= center[2]
    new = np.linalg.inv(link6) @ w2c
    normal, center, _ = largest_plane(handeye.transform(link6 @ new, pts), rng)
    print(f"修正后：桌面高度 {center[2]:+.3f} m，倾斜 {np.degrees(np.arccos(normal[2])):.1f}°")
    d = old[:3, :3].T @ new[:3, :3]
    print(f"手眼变化：旋转 {np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))):.1f}°，"
          f"平移 {np.round((new[:3, 3] - old[:3, 3]) * 1000, 1).tolist()} mm")
    if not args.write:
        print("没有写入。确认后加 --write。")
        return

    stamp = time.strftime("%Y%m%d_%H%M%S")
    for path in (handeye.PATH, FLANGE_PATH):
        if path.is_file():
            shutil.copyfile(path, path.with_name(f"{path.stem}.{stamp}.json"))
    handeye.save(new, method="table_level_at_observe")
    FLANGE_PATH.write_text(json.dumps({
        "mode": "eye_in_hand",
        "affine_mat": (np.linalg.inv(RY) @ new).tolist(),
        "note": "T_flange_cam 法兰→相机。世界点 = FK(法兰) @ T_flange_cam @ 相机点",
    }, indent=2), encoding="utf-8")
    print(f"已写入 {handeye.PATH} 和 {FLANGE_PATH}，旧文件备份带后缀 .{stamp}。重启 fafu/03 生效。")


if __name__ == "__main__":
    main()
