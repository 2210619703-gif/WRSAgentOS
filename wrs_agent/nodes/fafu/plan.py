"""Kitchen transit planning on recognized objects, inside the real joint limits.

All methods run on one owner thread. Planning never moves the arm; it leaves joint
frames that the node sends to hardware, then steps the model along as they finish.
"""

import math
from types import SimpleNamespace

import numpy as np

from wrs_agent.env.fafu_backend import FafuModel
from wrs_agent.env.kitchen_collision import load_arm, load_arm_links
from wrs_agent.env.kitchen_motion import JOINT_WEIGHT, TRANSIT_TILT, KitchenMotion
from wrs_agent.executor import SkillFailure
from wrs_agent.nodes.fafu import world as perception
from wrs_agent.nodes.fafu.collision import bodies
from wrs_agent.nodes.fafu.handeye import transform
from wrs_agent.nodes.grasp.data import GraspCandidate

LOOK = "__look__"
# Fingertips this far past a forward candidate's translation, as GraspNet's depth_m.
FORWARD_DEPTH = 0.02


class RealMotion(KitchenMotion):
    """The kitchen planner without its widened sim limits and with measured grasps."""

    # GraspNet poses are entered along the approach axis with the jaw open.
    approach_along_jaw = 0.08

    def _relax_limits(self):
        limits = np.asarray(self.model.real_limits, dtype=float)
        chain = self.model.chain
        chain.lmt_lo[:] = limits[:, 0].astype(np.float32)
        chain.lmt_up[:] = limits[:, 1].astype(np.float32)
        self.limits = limits.copy()
        self.model.limits = self.limits
        robot, indices = self.model.robot, self.model.indices

        def apply(q):
            q = np.asarray(q, dtype=float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError("关节角必须是 6 个有限数值。")
            if np.any(q < limits[:, 0] - 1e-5) or np.any(q > limits[:, 1] + 1e-5):
                raise ValueError("关节角超出了实机限位。")
            full = np.zeros_like(robot.qs)
            full[indices] = q
            robot.fk(full)

        self.model.apply = apply

    def _rest_on(self, name, surface, inside):
        """The table is as wide as the view; "put it down" means where it was seen."""
        if surface == "table":
            return np.asarray(self.rest[name][0], dtype=float).copy()
        return super()._rest_on(name, surface, inside)

    def _pour_axis(self, name):
        """Contents leave over the rim opposite the hand, wherever GraspNet put it."""
        spec = self.grasps.get(name)
        if spec is None:
            return super()._pour_axis(name)
        flat = np.array([spec[0][0], spec[0][1], 0.0])
        length = float(np.linalg.norm(flat))
        return super()._pour_axis(name) if length < 1e-6 else -flat / length


def real_limits(urdf, hardware, margin_deg):
    margin = math.radians(margin_deg)
    lo = np.maximum(urdf[:, 0], hardware[:, 0]) + margin
    hi = np.minimum(urdf[:, 1], hardware[:, 1]) - margin
    if np.any(lo >= hi):
        raise ValueError("URDF 与 robot.cfg 的关节范围没有交集")
    return np.column_stack((lo, hi))


class Planner:
    def __init__(self, config, catalog, handeye, hardware_limits):
        self.config, self.catalog, self.handeye = config, catalog, handeye
        # Label and candidate (camera frame, as executed) of the last planned pick.
        self.chosen = None
        self.model = FafuModel()
        limits = real_limits(np.asarray(self.model.limits, dtype=float), hardware_limits,
                             config["arm"]["joint_margin_deg"])
        self.model.real_limits = limits
        self.model.poses = {name: self.clip(values) for name, values in config["poses"].items()}
        self.home_boxes = self._arm_bounds(self.model.poses["home"])
        # The base stands on the table; the cloud replaces both once the camera looks.
        self.table_z = float(self.model.base_pos[2])
        # (low, high) xy corners of all table the camera has seen this run.
        self.table_xy = None
        self.classes = {}
        self.homes = {}
        self.objects = {}
        self.motion = None

    @property
    def limits(self):
        return self.model.real_limits

    def clip(self, q):
        return np.clip(np.asarray(q, dtype=float), self.limits[:, 0], self.limits[:, 1])

    def _arm_bounds(self, q):
        """World-aligned (low, high) corners of each arm collision box at ``q``."""
        self.model.apply(q)
        links = {link.name: link for link in self.model.robot.runtime_lnks}
        found = []
        attached = load_arm_links()
        for name, (center, half) in load_arm().items():
            tf = np.asarray(links[attached[name][0]].tf, dtype=float)
            middle = tf[:3, 3] + tf[:3, :3] @ np.asarray(center, dtype=float)
            extent = np.abs(tf[:3, :3]) @ np.asarray(half, dtype=float)
            found.append((middle - extent, middle + extent))
        return found

    def _table(self, table_z):
        """Center and size of the table box, kept in front of the folded home pose.

        The box covers the table the cloud has shown, run back to the base the arm
        stands on. Before the first look it is the catalog size in front of the base.
        The arm powers up folded at home, so the box cannot reach under it either.
        """
        size = np.asarray(self.catalog.table_size, dtype=float)
        base = np.asarray(self.model.base_pos, dtype=float)
        if self.table_xy is None:
            back, front = float(base[0]), float(base[0] + size[0])
            left, right = float(base[1] - size[1] / 2), float(base[1] + size[1] / 2)
        else:
            low, high = self.table_xy
            back, front = min(float(low[0]), float(base[0])), float(high[0])
            left, right = float(low[1]), float(high[1])
        for low, high in self.home_boxes:
            if low[2] < table_z + 0.005 and high[1] > left and low[1] < right:
                back = max(back, float(high[0]) + 0.01)
        back = min(back, front - 0.05)
        return ([(back + front) / 2, (left + right) / 2],
                np.array([front - back, right - left, size[2]]))

    def _measure_table(self, points_cam, world_from_cam):
        """Table height from this view's cloud, and the seen extent added to the run's."""
        cloud = np.asarray(points_cam, dtype=float).reshape(-1, 3)
        cloud = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > 0)]
        plane = perception.table_plane(transform(world_from_cam, cloud))
        if plane is None:
            print(f"[perceive] 点云里没找到桌面，沿用上次的高度 {self.table_z:+.3f} m", flush=True)
            return self.table_z
        table_z, low, high = plane
        if self.table_xy is not None:
            low = np.minimum(low, self.table_xy[0])
            high = np.maximum(high, self.table_xy[1])
        self.table_xy = (low, high)
        print(f"[perceive] 桌面：高度 {table_z:+.3f} m，已看到 x {low[0]:.2f}～{high[0]:.2f} m，"
              f"y {low[1]:.2f}～{high[1]:.2f} m", flush=True)
        return table_z

    def start(self, q):
        """First world: only the table, so the arm can move before anything is seen."""
        self.model.apply(self.clip(q))
        self.rebuild([], self.table_z, observed_at_ns=None)
        return self.read()

    def sync(self, q):
        """Plan from where the arm really is; the readback can sit just past a limit."""
        self.motion.model.apply(self.clip(q))
        return self.read()

    def read(self):
        return self.model.read()

    # -- World ------------------------------------------------------------------------

    def world_from_cam(self):
        link6 = next(link for link in self.model.robot.runtime_lnks if link.name == "link6")
        return np.asarray(link6.tf, dtype=float) @ self.handeye

    def perceive(self, detections, points_cam, observed_at_ns):
        """Rebuild every object from one still view. Returns the new object data.

        The table is the largest level plane in the cloud. Objects keep the height the
        camera saw.
        """
        perceive = self.config["perception"]
        world_from_cam = self.world_from_cam()
        table_z = self._measure_table(points_cam, world_from_cam)
        seen = perception.locate(
            detections, points_cam, world_from_cam, self.catalog, table_z=table_z,
            min_score=float(perceive["min_score"]), shrink=float(perceive["box_shrink"]),
        )
        seen = perception.merge(seen, float(perceive["merge_m"]))
        previous = {name: (key, np.asarray(self.objects[name].pos)) for name, key in
                    self.classes.items() if key != "table"}
        seen = perception.name(seen, previous, float(perceive["track_m"]))
        for item in seen:
            print(f"[perceive] {item.name}：中心 {np.round(item.pos, 3).tolist()} m，"
                  f"尺寸 {np.round(item.size, 3).tolist()} m", flush=True)
        self.rebuild(seen, table_z, observed_at_ns=observed_at_ns)
        return self.objects

    def rebuild(self, seen, table_z, *, observed_at_ns):
        model = self.model
        q = np.asarray(model.robot.qs[model.indices], dtype=float).copy()
        for _, obj in model.objects.values():
            obj.remove_from_scene(model.scene)
        hints = perception.selection_hints(seen)
        table_center, table_size = self._table(table_z)
        objects = {"table": perception.table_data(self.catalog, table_z, table_center, table_size)}
        classes = {"table": "table"}
        for item in seen:
            entry = self.catalog.classes[item.key]
            objects[item.name] = perception.object_data(item, entry, hints[item.name],
                                                        observed_at_ns)
            classes[item.name] = item.key
        model.objects = {}
        for name, data in objects.items():
            obj = model.wrs.wssop.box(
                pos=data.pos, rotmat=data.rotmat, xyz_lengths=data.geometry.xyz_lengths,
                rgb=data.rgb, alpha=data.alpha, name=name,
            )
            obj.add_to_scene(model.scene)
            model.objects[name] = (data, obj)
        model.bodies = bodies(self.catalog, classes,
                              {"table": table_size, **{item.name: item.size for item in seen}})
        self.motion = RealMotion(model)
        self.motion.model.apply(self.clip(q))
        # "Put it back" means where it was first seen this run, not where it is now.
        for name in objects:
            remembered = self.homes.get(name)
            if remembered is not None and remembered in objects:
                self.motion.home[name] = remembered
            elif self.motion.home.get(name) is not None:
                self.homes[name] = self.motion.home[name]
        self.table_z, self.classes, self.objects = table_z, classes, objects

    # -- Plans ------------------------------------------------------------------------

    def plan(self, skill, arguments):
        """A registered kitchen skill on the current world. Returns the frame count."""
        if skill == "move_named_pose" and arguments["pose"] not in self.model.poses:
            raise SkillFailure("unknown_pose")
        return self.motion.plan_skill(skill, arguments)

    def _full_pose(self, pos, rot, seed, free):
        """IK where the whole orientation matters: the camera must not roll."""
        motion = self.motion
        guesses = [np.asarray(seed, dtype=float), *list(motion._seeds(seed))[1:3]]
        guesses += [motion.search_rng.uniform(self.limits[:, 0], self.limits[:, 1])
                    for _ in range(24)]
        found = []
        for guess in guesses:
            q = motion._ik_pose(pos, rot, guess)
            if q is None:
                continue
            motion.model.apply(q)
            tf = np.asarray(motion.model.tcp.tf, dtype=float)
            if (float(np.linalg.norm(tf[:3, 3] - pos)) > 0.01
                    or float(np.linalg.norm(tf[:3, :3] - rot)) > 0.08):
                continue
            if any(float(np.max(np.abs(q - other))) < 0.05 for other in found):
                continue
            if free(q):
                found.append(q)
        motion.model.apply(seed)
        return sorted(found, key=lambda q: float(np.sum(np.abs(q - seed) * JOINT_WEIGHT)))

    def plan_observe(self):
        """Move to the joint pose named observe in real.toml, then the caller takes the picture."""
        return self.motion.plan_move_named_pose(SimpleNamespace(pose="observe"))

    def plan_look(self):
        """Joints that aim the camera at the table target, then a clear path there."""
        motion, view = self.motion, self.config["observe"]
        seed = motion._qs()
        link6 = next(link for link in self.model.robot.runtime_lnks if link.name == "link6")
        tool_in_link6 = np.linalg.inv(np.asarray(link6.tf, dtype=float)) @ np.asarray(
            self.model.tcp.tf, dtype=float)
        cam_in_link6_inv = np.linalg.inv(self.handeye)
        target = np.array([*view["target"], self.table_z], dtype=float)
        base = np.asarray(self.model.base_pos, dtype=float)
        toward = target[:2] - base[:2]
        toward = toward / max(float(np.linalg.norm(toward)), 1e-6)
        side = np.array([-toward[1], toward[0], 0.0])
        free = motion._transit_check(upright=TRANSIT_TILT if motion.held else None)
        try:
            for tilt in view["tilts_deg"]:
                t = math.radians(tilt)
                look = np.array([toward[0] * math.sin(t), toward[1] * math.sin(t), -math.cos(t)])
                cam_pos = target - look * float(view["height"]) / math.cos(t)
                candidates = []
                for yaw in view["yaws_deg"]:
                    y = math.radians(yaw)
                    x_axis = math.cos(y) * side + math.sin(y) * np.cross(look, side)
                    camera = np.eye(4)
                    camera[:3, :3] = np.column_stack((x_axis, np.cross(look, x_axis), look))
                    camera[:3, 3] = cam_pos
                    tool = camera @ cam_in_link6_inv @ tool_in_link6
                    candidates += self._full_pose(tool[:3, 3], tool[:3, :3], seed, free)
                if candidates:
                    goal = min(candidates,
                               key=lambda q: float(np.sum(np.abs(q - seed) * JOINT_WEIGHT)))
                    self.model.poses[LOOK] = goal
                    return motion.plan_move_named_pose(SimpleNamespace(pose=LOOK))
        finally:
            motion.model.apply(seed)
        raise SkillFailure("observe_pose_unreachable")

    def _shifted(self, candidate):
        """The candidate with its translation moved [grasp].translation_shift_m along the approach.

        GraspNet's translation lies on the surface the camera saw, so the fingers would
        close on the near side of a round object instead of around it.
        """
        shift = float(self.config.get("grasp", {}).get("translation_shift_m", 0.0))
        approach = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)[:, 0]
        translation = np.asarray(candidate.translation, dtype=float) + approach * shift
        return candidate.model_copy(update={"translation": translation.tolist()})

    def _preference(self, candidate, axes):
        """GraspNet score plus [grasp] bonuses; ``axes`` holds the approach and closing in world.

        GraspNet ranks without knowing this jaw: it favours side pinches across a fruit's
        long axis, at widths the 85 mm jaw barely spans.
        """
        grasp = self.config.get("grasp", {})
        down = float(np.clip(-axes[2, 0], 0.0, 1.0))
        flat = 1.0 - abs(float(axes[2, 1]))
        wide_from = float(grasp.get("wide_from_m", 0.07))
        wide = float(np.clip((candidate.width_m - wide_from) / 0.015, 0.0, 1.0))
        return (float(candidate.score)
                + float(grasp.get("prefer_top_down", 0.0)) * down
                + float(grasp.get("prefer_flat_jaw", 0.0)) * flat
                - float(grasp.get("wide_penalty", 0.0)) * wide)

    def _forward(self, name, world_from_cam):
        """Candidates in GraspNet's form that reach straight out from the base, jaw level.

        GraspNet proposes approaches from the camera side; on this arm those swing the
        wrist far off the base-to-object line and rarely have a joint solution.
        """
        grasp = self.config.get("grasp", {})
        pitches = grasp.get("forward_pitches_deg", [])
        data = self.model.objects[name][0]
        center = np.asarray(data.pos, dtype=float)
        lengths = np.asarray(data.geometry.xyz_lengths, dtype=float)
        rotmat = np.asarray(data.rotmat, dtype=float)
        radial = center[:2] - np.asarray(self.model.base_pos, dtype=float)[:2]
        radial = radial / max(float(np.linalg.norm(radial)), 1e-6)
        closing = np.array([-radial[1], radial[0], 0.0])
        width = float(np.abs(rotmat.T @ closing) @ lengths) + 0.01
        width = float(np.clip(width, 0.02, float(self.config["gripper"]["open_m"])))
        cam_from_world = np.linalg.inv(np.asarray(world_from_cam, dtype=float))
        candidates = []
        for pitch in pitches:
            p = math.radians(float(pitch))
            approach = np.array([radial[0] * math.cos(p), radial[1] * math.cos(p), -math.sin(p)])
            rotation = np.column_stack((approach, closing, np.cross(approach, closing)))
            tip = center + approach * float(grasp.get("forward_reach_m", 0.0))
            translation = tip - approach * FORWARD_DEPTH
            candidates.append(GraspCandidate(
                translation=transform(cam_from_world, translation).tolist(),
                rotation=(cam_from_world[:3, :3] @ rotation).ravel().tolist(),
                width_m=width, height_m=0.02, depth_m=FORWARD_DEPTH,
                score=float(grasp.get("forward_score", 0.6)),
            ))
        return candidates

    @staticmethod
    def _tip(candidate, world_from_cam):
        approach = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)[:, 0]
        tip = np.asarray(candidate.translation, dtype=float) + approach * candidate.depth_m
        return transform(world_from_cam, tip)

    def grasp_spec(self, name, candidate, world_from_cam, flip):
        """GraspNet's x approach and y closing become the tool's x and y on this object.

        GraspNet's translation sits where the fingers begin; the fingertips, which are
        this arm's tool point, are depth_m further along the approach.
        """
        rotation = np.asarray(candidate.rotation, dtype=float).reshape(3, 3)
        tip = self._tip(candidate, world_from_cam)
        axes = world_from_cam[:3, :3] @ rotation
        approach, closing = axes[:, 0], axes[:, 1] * (-1.0 if flip else 1.0)
        pos, rot = self.motion._pose(name)
        return (tuple(rot.T @ (tip - pos)), tuple(rot.T @ approach), tuple(rot.T @ closing))

    def plan_pick(self, name, candidates, world_from_cam):
        """Try the best GraspNet poses whose jaw does not come up from below.

        The arm cannot aim its fingers above horizontal at table height, so an upward
        approach never has a joint solution; skipping it leaves the eight tries for
        poses that can.
        """
        motion = self.motion
        reasons = []
        to_world = np.asarray(world_from_cam, dtype=float)[:3, :3]
        base = np.asarray(self.model.base_pos, dtype=float)
        forward = self._forward(name, world_from_cam)
        usable = []
        for source, candidate in ([("GraspNet", self._shifted(c)) for c in candidates]
                                  + [("前伸", c) for c in forward]):
            axes = to_world @ np.asarray(candidate.rotation, dtype=float).reshape(3, 3)
            if axes[2, 0] <= 1e-6:
                usable.append((self._preference(candidate, axes), source, candidate, axes[:, 0]))
        usable.sort(key=lambda entry: -entry[0])
        print(f"[pick] {name}：GraspNet 候选 {len(candidates)}，前伸候选 {len(forward)}，"
              f"从下往上接近的剔除 {len(candidates) + len(forward) - len(usable)}，"
              f"按偏好排序后规划前 {min(8, len(usable))} 个", flush=True)
        for index, (rank, source, candidate, approach) in enumerate(usable[:8]):
            tip = self._tip(candidate, world_from_cam)
            outward = math.atan2(tip[1] - base[1], tip[0] - base[0])
            pitch = math.degrees(math.asin(float(np.clip(-approach[2], -1.0, 1.0))))
            yaw = math.degrees(math.atan2(approach[1], approach[0]) - outward)
            yaw = (yaw + 180.0) % 360.0 - 180.0
            summary = (f"[pick]  #{index + 1} {source} 排序 {rank:.3f} 分数 {candidate.score:.3f} "
                       f"下倾 {pitch:.0f}° 偏离径向 {yaw:.0f}° 开口 {candidate.width_m * 1000:.0f} mm "
                       f"指尖 {np.round(tip, 3).tolist()}")
            for flip in (False, True):
                motion.grasps[name] = self.grasp_spec(name, candidate, world_from_cam, flip)
                motion.grasp_gaps[name] = float(np.clip(candidate.width_m / 2, 0.005, 0.03))
                try:
                    frames = motion.plan_pick(SimpleNamespace(object=name))
                    print(f"{summary} -> 成功", flush=True)
                    self.chosen = (f"#{index + 1} {source}", candidate)
                    return frames, candidate
                except SkillFailure as exc:
                    reasons.append(str(exc))
            print(f"{summary} -> {reasons[-1]}", flush=True)
        motion.grasps.pop(name, None)
        raise SkillFailure(max(set(reasons), key=reasons.count) if reasons
                           else "pick_unreachable_or_colliding")

    def segment_object(self, points_cam, mask, world_from_cam):
        """The world object whose box holds most of the segmented points."""
        cloud = points_cam[mask]
        cloud = cloud[np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > 0)]
        if len(cloud) < 30:
            raise SkillFailure("insufficient_target_depth")
        world = transform(world_from_cam, cloud)
        best, best_count = None, 0
        for name, (data, _) in self.model.objects.items():
            if name == "table":
                continue
            local = (world - np.asarray(data.pos)) @ np.asarray(data.rotmat)
            half = np.asarray(data.geometry.xyz_lengths) / 2 + 0.03
            count = int(np.count_nonzero((np.abs(local) <= half).all(axis=1)))
            if count > best_count:
                best, best_count = name, count
        return best if best_count >= len(world) // 3 else None

    def frames(self):
        return [(np.asarray(f["qs"], dtype=float).tolist(), f["held"]) for f in self.motion.path]
