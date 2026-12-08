"""Per-request ``flow_shift`` and ``boundary_ratio`` through the shared interfaces:
``SamplingParams`` validates both and the Wan2.2 A14B configs take
``boundary_ratio`` from a video request, ``TimestepPreparationStage`` gives a
request's ``flow_shift`` the schedule of a server started at it (or refuses it
where the scheduler takes none), and ``DenoisingStage._handle_boundary_ratio``
moves the expert switch."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import torch
from fastapi import FastAPI

from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan2_2_T2V_A14B_Config
from sglang.multimodal_gen.configs.sample.lingbot_world import (
    LingBotWorldSamplingParams,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.wan import (
    Turbo_Wan2_2_I2V_A14B_SamplingParam,
    Wan2_2_I2V_A14B_SamplingParam,
    Wan2_2_T2V_A14B_SamplingParam,
    Wan2_2_TI2V_5B_SamplingParam,
)
from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    request_model_kwargs,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    base,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    timestep_preparation as module,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.test.test_utils import CustomTestCase

_ARGS = SimpleNamespace(pipeline_config=Wan2_2_T2V_A14B_Config())
_SERVER_SHIFT = _ARGS.pipeline_config.flow_shift  # 12.0


def _request(**kwargs):
    return Req(sampling_params=Wan2_2_T2V_A14B_SamplingParam(**kwargs))


def _stage(scheduler=None, extra=()):
    if scheduler is None:
        scheduler = FlowUniPCMultistepScheduler(shift=_SERVER_SHIFT)
    with patch.object(base, "get_global_server_args", return_value=_ARGS):
        return module.TimestepPreparationStage(
            scheduler, prepare_extra_set_timesteps_kwargs=list(extra)
        )


def _prepare(stage, **kwargs):
    batch = _request(num_inference_steps=40, **kwargs)
    with patch.object(
        module, "get_local_torch_device", return_value=torch.device("cpu")
    ):
        stage.forward(batch, _ARGS)
    return batch


def _timesteps(stage, **kwargs):
    return _prepare(stage, **kwargs).timesteps


def _server_schedule(shift):
    """The timesteps and sigmas of a server started at ``shift``."""
    scheduler = FlowUniPCMultistepScheduler(shift=shift)
    scheduler.set_timesteps(40, device="cpu")
    return scheduler.timesteps, scheduler.sigmas


def _euler_schedule(shift):
    """The timesteps of a flow-match Euler scheduler at ``shift``."""
    scheduler = FlowMatchEulerDiscreteScheduler(shift=shift)
    scheduler.set_timesteps(40, device="cpu")
    return scheduler.timesteps


class TestWan22RequestOverrides(CustomTestCase):
    def test_sampling_params_refuse_a_flow_shift_that_is_not_positive_finite(self):
        for flow_shift in (0.0, -1.0, float("nan"), float("inf"), True, "5"):
            for cls in (SamplingParams, Wan2_2_T2V_A14B_SamplingParam):
                with (
                    self.subTest(cls=cls.__name__, flow_shift=flow_shift),
                    self.assertRaisesRegex(ValueError, "flow_shift"),
                ):
                    cls(flow_shift=flow_shift)
        self.assertEqual(SamplingParams(flow_shift=5).flow_shift, 5)

    def test_the_stage_refuses_a_flow_shift_set_after_the_params_are_built(self):
        # A flow_shift set on the request after its params are built.
        batch = _request(num_inference_steps=40)
        batch.flow_shift = float("nan")
        with (
            patch.object(
                module, "get_local_torch_device", return_value=torch.device("cpu")
            ),
            self.assertRaisesRegex(ValueError, "flow_shift"),
        ):
            _stage().forward(batch, _ARGS)

    def test_the_video_api_refuses_an_invalid_diffusers_kwargs_flow_shift(self):
        # /v1/videos checks a diffusers_kwargs flow_shift before the request is
        # prepared or queued (400), and hands a valid one to the request.
        prepared = []

        class Sampling:
            def prepare_video_request_for_queue(self, batch):
                prepared.append(batch.flow_shift)
                raise ValueError("stop after the preparation")

            def cleanup_video_request(self, batch):
                pass

        sampling = Sampling()
        app = FastAPI()
        app.include_router(video_api.router)

        async def post(flow_shift):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
            ) as client:
                return await client.post(
                    "/v1/videos",
                    json={
                        "prompt": "a fox",
                        "diffusers_kwargs": {"flow_shift": flow_shift},
                    },
                )

        server_args = SimpleNamespace(
            input_save_path=None, output_path=None, served_model_name="test"
        )
        with (
            patch.object(video_api, "get_global_server_args", return_value=server_args),
            patch.object(
                video_api, "resolve_sampling_params_cls", return_value=SamplingParams
            ),
            patch.object(
                video_api, "_build_video_sampling_params", return_value=sampling
            ),
            patch.object(
                video_api,
                "prepare_request",
                side_effect=lambda **_: SimpleNamespace(
                    sampling_params=sampling, extra={}
                ),
            ),
        ):
            for flow_shift in (0.0, -1.0, True, "5"):
                with self.subTest(flow_shift=flow_shift):
                    response = asyncio.run(post(flow_shift))
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(
                        "diffusers_kwargs.flow_shift", response.json()["detail"]
                    )
            self.assertEqual(prepared, [])
            asyncio.run(post(5))
        self.assertEqual(prepared, [5.0])

    def test_dual_expert_wan22_configs_take_boundary_ratio_from_a_request(self):
        request = VideoGenerationsRequest(prompt="a fox in snow", boundary_ratio=0.9)
        for cls in (
            Wan2_2_T2V_A14B_SamplingParam,
            Wan2_2_I2V_A14B_SamplingParam,
            Turbo_Wan2_2_I2V_A14B_SamplingParam,
        ):
            with self.subTest(cls=cls.__name__):
                kwargs = request_model_kwargs(request, cls, "video")
                self.assertEqual(kwargs, {"boundary_ratio": 0.9})
                self.assertEqual(Req(sampling_params=cls(**kwargs)).boundary_ratio, 0.9)
        # One transformer: no expert switch to move.
        for cls in (
            SamplingParams,
            Wan2_2_TI2V_5B_SamplingParam,
            LingBotWorldSamplingParams,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertEqual(request_model_kwargs(request, cls, "video"), {})
        # A JSON string is refused when the params are built, before any stage.
        request = VideoGenerationsRequest(prompt="a fox in snow", boundary_ratio="0.9")
        kwargs = request_model_kwargs(request, Wan2_2_T2V_A14B_SamplingParam, "video")
        with self.assertRaisesRegex(ValueError, "boundary_ratio"):
            Wan2_2_T2V_A14B_SamplingParam(**kwargs)

    def test_denoising_switches_experts_at_the_request_boundary(self):
        # _handle_boundary_ratio reads only the server's boundary, the
        # request's and the scheduler: no transformer or attention backend.
        stage = DenoisingStage.__new__(DenoisingStage)
        scheduler = FlowUniPCMultistepScheduler(shift=_SERVER_SHIFT)
        for boundary_ratio, timestep in ((0.9, 900.0), (None, 875.0)):
            with self.subTest(boundary_ratio=boundary_ratio):
                batch = _request(boundary_ratio=boundary_ratio)
                self.assertAlmostEqual(
                    stage._handle_boundary_ratio(_ARGS, batch, scheduler), timestep
                )

    def test_timesteps_follow_the_request_flow_shift(self):
        stage = _stage()
        default = _prepare(stage)
        self.assertIs(default.scheduler, stage.scheduler)
        timesteps, sigmas = _server_schedule(_SERVER_SHIFT)
        self.assertTrue(torch.equal(default.timesteps, timesteps))
        self.assertTrue(torch.equal(default.scheduler.sigmas, sigmas))
        # A request for 12.0, the server's shift, gets the same schedule bit for
        # bit, from the server's scheduler.
        batch = _prepare(stage, flow_shift=12.0)
        self.assertIs(batch.scheduler, stage.scheduler)
        self.assertTrue(torch.equal(batch.timesteps, timesteps))
        self.assertTrue(torch.equal(batch.scheduler.sigmas, sigmas))
        # Another shift gets the schedule of a server started at it, bit for bit.
        for flow_shift in (5.0, 3.0):
            with self.subTest(flow_shift=flow_shift):
                batch = _prepare(stage, flow_shift=flow_shift)
                timesteps, sigmas = _server_schedule(flow_shift)
                self.assertTrue(torch.equal(batch.timesteps, timesteps))
                self.assertTrue(torch.equal(batch.scheduler.sigmas, sigmas))
                self.assertFalse(torch.equal(batch.timesteps, default.timesteps))
        # The request's shift does not stay with the scheduler.
        self.assertTrue(torch.equal(_timesteps(stage), default.timesteps))
        self.assertEqual(stage.scheduler.config.shift, _SERVER_SHIFT)
        # An int is the same shift as its float.
        self.assertTrue(
            torch.equal(_timesteps(stage, flow_shift=5), _server_schedule(5.0)[0])
        )

    def test_a_pipeline_shift_argument_takes_precedence(self):
        # The pipeline's shift goes to the server's scheduler as it is.
        stage = _stage(extra=[lambda batch, server_args: ("shift", 3.0)])
        scheduler = FlowUniPCMultistepScheduler(shift=_SERVER_SHIFT)
        scheduler.set_timesteps(40, device="cpu", shift=3.0)
        self.assertTrue(
            torch.equal(_timesteps(stage, flow_shift=5.0), scheduler.timesteps)
        )

    def test_a_scheduler_that_takes_no_shift_refuses_a_request_flow_shift(self):
        for scheduler in (
            FlowMatchEulerDiscreteScheduler(shift=_SERVER_SHIFT),
            FlowUniPCMultistepScheduler(use_dynamic_shifting=True),
        ):
            with (
                self.subTest(scheduler=type(scheduler).__name__),
                self.assertRaisesRegex(ValueError, "flow_shift"),
            ):
                _timesteps(_stage(scheduler), flow_shift=5.0)
        # Without one, or with the server's own (`sglang generate --flow-shift`
        # puts it on the request too), the scheduler's own schedule.
        stage = _stage(FlowMatchEulerDiscreteScheduler(shift=_SERVER_SHIFT))
        for flow_shift in (None, _SERVER_SHIFT):
            with self.subTest(flow_shift=flow_shift):
                self.assertTrue(
                    torch.equal(
                        _timesteps(stage, flow_shift=flow_shift),
                        _euler_schedule(_SERVER_SHIFT),
                    )
                )

    def test_rollout_request_keeps_the_rollout_scheduler(self):
        # Rollout maps the serving UniPC scheduler to flow-match Euler at the
        # server's shift; its set_timesteps takes no shift, so only the
        # server's own is accepted.
        for flow_shift in (None, _SERVER_SHIFT):
            with self.subTest(flow_shift=flow_shift):
                self.assertTrue(
                    torch.equal(
                        _timesteps(_stage(), rollout=True, flow_shift=flow_shift),
                        _euler_schedule(_SERVER_SHIFT),
                    )
                )
        with self.assertRaisesRegex(ValueError, "rollout"):
            _timesteps(_stage(), rollout=True, flow_shift=5.0)

    def test_dedup_fingerprint_tells_flow_shift_and_rollout_apart(self):
        stage = _stage()

        def fingerprint(**kwargs):
            return stage.build_dedup_fingerprint(_request(**kwargs), _ARGS)

        self.assertEqual(fingerprint(), fingerprint())
        self.assertEqual(fingerprint(flow_shift=5.0), fingerprint(flow_shift=5.0))
        self.assertNotEqual(fingerprint(flow_shift=5.0), fingerprint())
        self.assertNotEqual(fingerprint(rollout=True), fingerprint())


if __name__ == "__main__":
    unittest.main()
