"""Grasp inference owns bounded proposals and their scene data, never a robot handle."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from pydantic import Field

from wrs_agent.errors import AgentError, error_info, known_error_info
from wrs_agent.executor import ActionExecutor, SkillFailure
from wrs_agent.nodes.grasp.data import GraspData, GraspPreview, GraspSet, LatestGrasps, pack_grasps
from wrs_agent.nodes.node import Node
from wrs_agent.nodes.segmentation.data import SegmentInfo, read_segment
from wrs_agent.nodes.vision.artifacts import ArtifactCache, ArtifactRequest, artifact_owner
from wrs_agent.schemas import Boundary, Empty, Name, VisionData, new_id
from wrs_agent.skills.vision.grasping import INFER_GRASPS, GraspsOutput


class GraspNetOptions(Boundary):
    weights: Path = Field(strict=False)
    weights_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source: Path = Field(strict=False)
    source_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    segmentation: Name = "sam3"
    max_width_m: float = Field(default=0.085, gt=0, le=0.1)
    limit_width: bool = True


@dataclass
class GraspState:
    version: int = 0
    completed: int = 0

    def snapshot(self):
        return VisionData(completed=self.completed, health="ready")


class GraspNetNode(Node):
    node_type = "vision"
    action_service = True
    options_type = GraspNetOptions

    def _predictor(self):
        from wrs_agent.nodes.grasp.graspnet import GraspNetPredictor

        return GraspNetPredictor(
            self.options.weights, self.options.weights_sha256, source=self.options.source,
            source_revision=self.options.source_revision, max_width_m=self.options.max_width_m,
            limit_width=self.options.limit_width,
        )

    async def setup(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graspnet")
        self.on_close(self._close_worker)
        self.loop = asyncio.get_running_loop()
        self.predictor = await self.loop.run_in_executor(self.worker, self._predictor)
        self.cache = ArtifactCache(capacity=1)
        self.on_close(self.cache.clear)
        self.latest_request = None
        self.display = None
        self.actions(ActionExecutor(
            self.journal, state=GraspState(), skills=(INFER_GRASPS.bind(self.infer),),
            backend="graspnet", features_extra={"robot_controls": False, "controller_flush": False,
                                              "verification": "task_scoped_grasp_proposals",
                                              "stop_scope": "grasp_proposals"},
        ))
        self.transport.register_handler("request/grasp/data", self.read, binary=True)
        self.transport.register_handler("request/grasp/latest", self.latest)
        self.transport.register_handler("request/grasp/preview", self.preview)
        self.transport.register_handler("request/grasp/preview_data", self.preview_data, binary=True)
        self.discover()
        self.spawn(self._expire())

    async def _close_worker(self):
        await asyncio.to_thread(self.worker.shutdown, wait=True, cancel_futures=True)

    async def _expire(self):
        while True:
            await asyncio.sleep(1)
            self.cache.expire()

    async def _check_segment(self, segment):
        request = ArtifactRequest(artifact_id=segment.segment_id, task_id=segment.owner.task_id)
        reply = await self.connect(self.options.segmentation).request(
            "request/segmentation/info", request.model_dump(),
        )
        if SegmentInfo.model_validate(reply["segment"]) != segment:
            raise AgentError("segment_changed")

    def _grasp_data(self, candidates, segment, owner):
        return GraspData(GraspSet(
            candidate_set_id=new_id(), owner=owner, segment=segment.info,
            model=self.predictor.name, weights_sha256=self.predictor.sha256,
            source_revision=self.predictor.revision, candidates=candidates,
        ), segment)

    async def infer(self, state, args, stop, progress):
        from wrs_agent.nodes.grasp.graspnet import InferenceResult

        self.latest_request = None  # A new attempt must not display an older task's proposals.
        self.display = None
        self.cache.clear()  # Release the previous retained RGB/depth/cloud/mask before inference.
        owner = artifact_owner(self.executor)
        try:
            await self.registry.refresh([self.options.segmentation])
            segment, age = await read_segment(self.connect(self.options.segmentation),
                                              args.segment_id, owner.task_id)
            observed_at = time.monotonic() - age
            if age >= self.cache.ttl:
                raise SkillFailure("observation_stale")
            if stop.is_set():
                return False
            outcome = await self.loop.run_in_executor(
                self.worker, partial(self.predictor.infer, segment.arrays["points"], segment.mask),
            )
            if not isinstance(outcome, InferenceResult):
                raise SkillFailure("invalid_graspnet_output")
            if stop.is_set():
                return False
            await self._check_segment(segment.info)
            note = {
                "no_grasp_within_gripper_width": (
                    f"开口超过 {self.options.max_width_m * 1000:.0f} mm，只显示，不会执行"
                ),
                "grasp_roi_rejected_as_background": "不在目标区域内，只显示，不会执行",
            }.get(outcome.error, "")
            if outcome.preview:
                self.display = (self._grasp_data(outcome.preview, segment, owner),
                                time.monotonic(), note)
            if outcome.error:
                failure = error_info(outcome.error)
                if outcome.message:
                    failure = failure.model_copy(update={"message": outcome.message})
                raise AgentError(failure)
            data = self.display[0]
            size = segment.nbytes + len(data.info.model_dump_json().encode())
            self.cache.put(data.info.candidate_set_id, owner, data, nbytes=size,
                           observed_at=observed_at)
        except AgentError as exc:
            failure = exc.error
            if exc.code in {"node_unavailable", "node_not_ready", "request_timeout"}:
                failure = error_info(
                    "segmentation_unavailable", node_id=self.options.segmentation,
                    stage=exc.error.stage or (
                        "observe" if exc.code == "request_timeout" else "discovery"
                    ),
                )
            raise SkillFailure(failure) from exc
        except TimeoutError as exc:
            raise SkillFailure(error_info("segmentation_unavailable",
                                         node_id=self.options.segmentation)) from exc
        except ValueError as exc:
            raise SkillFailure(known_error_info(str(exc)) or
                               error_info("invalid_graspnet_output")) from exc
        except RuntimeError as exc:
            raise SkillFailure(error_info("grasp_inference_failed")) from exc
        state.completed += 1
        self.latest_request = ArtifactRequest(artifact_id=data.info.candidate_set_id,
                                             task_id=owner.task_id)
        return GraspsOutput(candidate_set_id=data.info.candidate_set_id,
                            observation_id=segment.info.observation.observation_id,
                            count=len(data.info.candidates))

    async def preview(self, payload):
        Empty.model_validate(payload)
        shown = self.display
        if shown is None:
            raise AgentError("grasp_not_available")
        data, saved, note = shown
        age = time.monotonic() - saved
        if age > self.cache.ttl:
            self.display = None
            raise AgentError("artifact_expired")
        return GraspPreview(candidate_set_id=data.info.candidate_set_id,
                            task_id=data.info.owner.task_id,
                            observation_id=data.info.segment.observation.observation_id,
                            age_s=age, note=note).model_dump()

    async def preview_data(self, payload):
        request = ArtifactRequest.model_validate(payload)
        shown = self.display
        if shown is None:
            raise AgentError("grasp_not_available")
        data, saved, _ = shown
        if (data.info.candidate_set_id != request.artifact_id
                or data.info.owner.task_id != request.task_id):
            raise AgentError("artifact_task_mismatch")
        age = time.monotonic() - saved
        if age > self.cache.ttl:
            self.display = None
            raise AgentError("artifact_expired")
        return await asyncio.to_thread(pack_grasps, data, age)

    async def latest(self, payload):
        Empty.model_validate(payload)
        request = self.latest_request
        if request is None:
            raise AgentError("grasp_not_available")
        data, _ = self.cache.get(request, self.executor)
        await self._check_segment(data.segment.info)
        data, age = self.cache.get(request, self.executor)
        if request != self.latest_request:
            raise AgentError("grasp_changed")
        return LatestGrasps(candidate_set_id=data.info.candidate_set_id,
                            task_id=data.info.owner.task_id,
                            observation_id=data.info.segment.observation.observation_id,
                            age_s=age).model_dump()

    async def read(self, payload):
        request = ArtifactRequest.model_validate(payload)
        data, age = self.cache.get(request, self.executor)
        await self._check_segment(data.segment.info)
        packet = await asyncio.to_thread(pack_grasps, data, age)
        self.cache.get(request, self.executor)
        return packet
