"""Adapter for a pinned local graspnet-baseline checkout and its CUDA extensions.

Changes from the supplied version:
- Validate the RGB-aligned XYZ image and ROI mask shapes.
- Support balanced and target_only sampling modes.
- Report ROI/Objectness, target-cloud geometry, and predicted-width diagnostics.
- Filter executable candidates using the configured physical gripper opening.
- Keep grasp translations in the camera optical frame; this adapter does not
  perform camera-to-robot calibration or visualization transforms.

IMPORTANT: target_only is useful for diagnosing target coverage, but changes the
input distribution seen by the pretrained model. Validate grasp quality before
using it for robot motion.
"""

import importlib
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wrs_agent.errors import AgentError, error_info
from wrs_agent.nodes.grasp.data import GraspCandidate
from wrs_agent.nodes.vision.artifacts import checkpoint_path


def sample_scene(points, mask, *, count=20000, target_ratio=0.5, seed=0, mode="balanced"):
    """Sample XYZ points with target-ROI bias and preserve ROI membership.

    Args:
        points: HxWx3 XYZ array in meters, in the camera optical frame.
        mask: HxW boolean target mask aligned to ``points``.
        count: Number of points passed to GraspNet.
        target_ratio: Fraction of samples drawn from valid target pixels.
            Remaining samples are drawn from valid background pixels.
        seed: Random seed for reproducible sampling.

    Returns:
        cloud: (count, 3) float32 XYZ array.
        roi: (count,) bool array indicating target membership per sampled point.
    """
    points = np.asarray(points)
    mask = np.asarray(mask, dtype=bool)

    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("invalid_point_cloud_shape")
    if mask.shape != points.shape[:2]:
        raise ValueError("invalid_roi_mask_shape")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("invalid_point_count")
    if not np.isfinite(target_ratio) or not 0.0 < target_ratio <= 1.0:
        raise ValueError("invalid_target_sample_ratio")

    valid = np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)
    flat_valid = valid.ravel()
    flat_mask = mask.ravel()

    target_pixels = np.flatnonzero(flat_valid & flat_mask)
    background_pixels = np.flatnonzero(flat_valid & ~flat_mask)

    if len(target_pixels) < 64:
        raise ValueError("insufficient_target_depth")
    if mode not in ("balanced", "target_only"):
        raise ValueError("invalid_sampling_mode")

    rng = np.random.default_rng(seed)

    # A/B diagnostic: target_only removes distant scene background before FPS.
    # This is a diagnostic mode, not automatically the best production setting.
    if mode == "target_only":
        pixels = rng.choice(
            target_pixels, size=count, replace=(len(target_pixels) < count)
        )
        cloud = np.ascontiguousarray(
            points.reshape(-1, 3)[pixels], dtype=np.float32
        )
        roi = np.ones(count, dtype=bool)
        return cloud, roi
    target_count = min(count, max(1, int(round(count * target_ratio))))
    background_count = count - target_count

    def draw(pool, number):
        if number <= 0 or len(pool) == 0:
            return np.empty(0, dtype=np.int64)
        return rng.choice(pool, size=number, replace=(len(pool) < number))

    target_sample = draw(target_pixels, target_count)
    background_sample = draw(background_pixels, background_count)

    # If no valid background exists, fill the complete input from the target.
    if len(background_sample) < background_count:
        missing = background_count - len(background_sample)
        target_sample = np.concatenate(
            [target_sample, draw(target_pixels, missing)]
        )

    pixels = np.concatenate([target_sample, background_sample])
    if len(pixels) != count:
        raise RuntimeError("point_sampling_count_mismatch")
    rng.shuffle(pixels)

    cloud = np.ascontiguousarray(
        points.reshape(-1, 3)[pixels], dtype=np.float32
    )
    roi = flat_mask[pixels].astype(bool, copy=False)
    return cloud, roi


# The caller may use this helper before inference to inspect the target cloud.
def target_cloud_stats(points, mask):
    points = np.asarray(points)
    mask = np.asarray(mask, dtype=bool)
    if points.ndim != 3 or points.shape[2] != 3 or mask.shape != points.shape[:2]:
        raise ValueError("invalid_point_cloud_or_mask_shape")
    valid = np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0) & mask
    xyz = np.asarray(points[valid], dtype=np.float32)
    if len(xyz) == 0:
        return {"count": 0}
    return {
        "count": int(len(xyz)),
        "unique_xyz": int(len(np.unique(xyz, axis=0))),
        "x_range_m": float(np.ptp(xyz[:, 0])),
        "y_range_m": float(np.ptp(xyz[:, 1])),
        "z_range_m": float(np.ptp(xyz[:, 2])),
        "center_m": xyz.mean(axis=0).tolist(),
    }


def target_rows(rows, cloud, roi, seed_indices, objectness):
    """Keep decoded grasps whose originating seed is both ROI and foreground."""
    rows = np.asarray(rows)
    seed_indices = np.asarray(seed_indices)
    objectness = np.asarray(objectness)

    if (rows.ndim != 2 or rows.shape[1] != 17 or not np.isfinite(rows).all()
            or seed_indices.ndim != 1 or seed_indices.dtype.kind not in "iu"
            or objectness.shape != seed_indices.shape or objectness.dtype != np.bool_
            or np.any(seed_indices < 0) or np.any(seed_indices >= len(cloud))
            or roi.shape != (len(cloud),) or roi.dtype != np.bool_):
        raise ValueError("invalid_graspnet_output")

    # In the pinned GraspNet Baseline decoder, pred_decode keeps objectness==1
    # seeds and preserves their order. Verify this contract before ROI filtering.
    foreground_indices = seed_indices[objectness]
    if (len(rows) != len(foreground_indices)
            or not np.allclose(
                rows[:, 13:16], cloud[foreground_indices], rtol=0, atol=1e-6
            )):
        raise ValueError("invalid_graspnet_output")

    selected = rows[roi[foreground_indices]]
    if not len(selected):
        roi_sampled = int(roi.sum())
        roi_seeded = int(roi[seed_indices].sum())
        roi_foreground = int(np.sum(roi[seed_indices] & objectness))
        code = (
            "grasp_roi_not_sampled" if roi_sampled == 0 else
            "grasp_roi_no_seed" if roi_seeded == 0 else
            "grasp_roi_rejected_as_background"
        )
        error = error_info(code)
        counts = (
            f" ROI采样点 {roi_sampled}/{len(cloud)}；"
            f"ROI种子 {roi_seeded}/{len(seed_indices)}；"
            f"ROI前景种子 {roi_foreground}；"
            f"场景前景候选 {len(rows)}；ROI候选 0。"
        )
        raise AgentError(error.model_copy(update={"message": error.message + counts}))
    return selected


def candidates_from_rows(rows, *, max_width_m):
    if rows.ndim != 2 or rows.shape[1] != 17 or not np.isfinite(rows).all():
        raise ValueError("invalid_graspnet_output")
    usable = rows[
        (rows[:, 1] > 0)
        & (rows[:, 1] <= max_width_m)
        & (rows[:, 0] >= 0)
    ]
    usable = usable[np.argsort(-usable[:, 0], kind="stable")[:32]]
    if not len(usable):
        raise ValueError("no_grasp_within_gripper_width")
    return [
        GraspCandidate(
            score=float(row[0]),
            width_m=float(row[1]),
            height_m=float(row[2]),
            depth_m=float(row[3]),
            rotation=row[4:13].tolist(),
            translation=row[13:16].tolist(),
        )
        for row in usable
    ]


def display_candidates(rows):
    """Preview target poses, including widths the gripper may not execute."""
    try:
        return candidates_from_rows(rows, max_width_m=0.2)
    except ValueError as exc:
        if str(exc) == "no_grasp_within_gripper_width":
            return []
        raise


@dataclass(frozen=True)
class InferenceResult:
    candidates: list = field(default_factory=list)
    preview: list = field(default_factory=list)
    error: str | None = None
    message: str = ""


def baseline_module(source, revision):
    """Upstream uses bare imports. Confine its search paths to this dedicated node process."""
    root = Path(source).resolve(strict=True)
    actual = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    if actual != revision:
        raise ValueError("graspnet_source_revision_mismatch")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--"],
        check=True, capture_output=True, timeout=10,
    )
    paths = [root / name for name in ("models", "dataset", "utils")]
    if not all(path.is_dir() for path in paths):
        raise ValueError("invalid_graspnet_source")
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    module = importlib.import_module("graspnet")
    if Path(module.__file__).resolve() != root / "models" / "graspnet.py":
        raise ValueError("unexpected_graspnet_module")
    return module


class GraspNetPredictor:
    name = "graspnet-baseline"

    def __init__(
        self, weights, sha256, *, source, source_revision,
        # Physical maximum inner opening: 85 mm = 0.085 m.
        # Keep this in meters because GraspNet decoded widths are in meters.
        max_width_m=0.085, limit_width=True,
        num_points=20000, target_sample_ratio=0.5,
        sampling_mode="target_only",
    ):
        if not np.isfinite(max_width_m) or max_width_m <= 0:
            raise ValueError("invalid_max_gripper_width")
        path = checkpoint_path(weights, sha256)
        module = baseline_module(source, source_revision)
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("graspnet_requires_cuda_extensions")
        self.torch, self.decode = torch, module.pred_decode
        self.sha256, self.revision = sha256, source_revision
        self.max_width_m = max_width_m
        self.limit_width = limit_width
        self.num_points = num_points
        self.target_sample_ratio = target_sample_ratio
        if sampling_mode not in ("balanced", "target_only"):
            raise ValueError("invalid_sampling_mode")
        self.sampling_mode = sampling_mode
        self.model = module.GraspNet(
            input_feature_dim=0,
            num_view=300,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        ).to("cuda")
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def infer(self, points, mask):
        cloud, roi = sample_scene(
            points,
            mask,
            count=self.num_points,
            target_ratio=self.target_sample_ratio,
            mode=self.sampling_mode,
        )

        # Geometry diagnostics help distinguish a bad ROI/depth map from a
        # network decoding or downstream coordinate-transform problem.
        target_xyz = cloud[roi]
        unique_target = np.unique(target_xyz, axis=0)
        print(
            "\n========== GraspNet Target Geometry =========="
            f"\nROI点云数量: {len(target_xyz)}"
            f"\nROI唯一XYZ数量: {len(unique_target)}"
            f"\nROI中心(m): {target_xyz.mean(axis=0).round(4).tolist()}"
            f"\nROI尺寸XYZ(m): {np.ptp(target_xyz, axis=0).round(4).tolist()}"
            "\n===============================================",
            flush=True,
        )

        try:
            with self.torch.inference_mode():
                tensor = self.torch.from_numpy(cloud[None]).to("cuda")
                result = self.model({"point_clouds": tensor})
                rows = self.decode(result)[0].detach().cpu().numpy()
                indices = result["fp2_inds"][0].detach().cpu().numpy()
                objectness_scores = result["objectness_score"][0]
                objectness = (
                    objectness_scores.argmax(dim=0).detach().cpu().numpy() == 1
                )
        except self.torch.cuda.OutOfMemoryError as exc:
            raise ValueError("grasp_gpu_out_of_memory") from exc

        # Diagnostic counters: useful when all target seeds are classified as background.
        if (indices.ndim != 1 or objectness.ndim != 1
                or indices.shape != objectness.shape):
            raise ValueError("invalid_graspnet_output")
        roi_seed = roi[indices]
        foreground_count = int(objectness.sum())
        roi_seed_count = int(roi_seed.sum())
        roi_foreground_count = int(np.sum(roi_seed & objectness))
        print(
            "\n========== GraspNet Objectness Debug ==========\n"
            f"采样模式: {self.sampling_mode}\n"
            f"输入点云: {len(cloud)}\n"
            f"ROI采样点: {int(roi.sum())}\n"
            f"背景采样点: {int((~roi).sum())}\n"
            f"网络种子点: {len(indices)}\n"
            f"前景种子点: {foreground_count}\n"
            f"背景种子点: {len(indices) - foreground_count}\n"
            f"ROI种子点: {roi_seed_count}\n"
            f"ROI前景种子点: {roi_foreground_count}\n"
            "===============================================\n",
            flush=True,
        )

        try:
            selected = target_rows(rows, cloud, roi, indices, objectness)
        except AgentError as exc:
            # Important: do NOT preview all-scene rows here. Those poses may belong
            # to the table/background and were the source of misleading displays.
            if exc.code != "grasp_roi_rejected_as_background":
                raise
            return InferenceResult([], [], exc.code, exc.error.message)

        # Widths in GraspNet rows are meters. Print the range before applying
        # the 85 mm jaw limit, so a wider proposal is visible in the log.
        predicted_widths = selected[:, 1]
        valid_width_count = int(np.sum(
            (predicted_widths > 0) & (predicted_widths <= self.max_width_m)
            & (selected[:, 0] >= 0)
        ))
        positive_widths = predicted_widths[predicted_widths > 0]
        print(
            "\n========== GraspNet Width Debug =========="
            f"\nROI候选总数: {len(selected)}"
            f"\n正宽度候选数: {len(positive_widths)}"
            f"\n软件夹爪宽度上限: {self.max_width_m * 1000:.1f} mm"
            f"\n可执行宽度候选数: {valid_width_count}"
            f"\n预测宽度范围(mm): "
            f"{(positive_widths.min() * 1000 if len(positive_widths) else float('nan')):.1f}"
            f" ~ {(positive_widths.max() * 1000 if len(positive_widths) else float('nan')):.1f}"
            "\n==========================================",
            flush=True,
        )

        preview = display_candidates(selected)
        if not self.limit_width:
            if not preview:
                return InferenceResult([], [], "no_grasp_within_gripper_width")
            return InferenceResult(preview, preview)

        try:
            usable = candidates_from_rows(selected, max_width_m=self.max_width_m)
        except ValueError as exc:
            if str(exc) != "no_grasp_within_gripper_width":
                raise
            return InferenceResult(
                [], preview, "no_grasp_within_gripper_width",
                f"没有候选满足软件宽度上限 {self.max_width_m * 1000:.1f} mm；"
                "请核对 max_width_m 是否等于夹爪实际最大内开口。",
            )
        return InferenceResult(usable, usable)
