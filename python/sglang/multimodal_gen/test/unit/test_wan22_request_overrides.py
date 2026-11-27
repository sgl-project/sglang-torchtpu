"""Wan2.2-T2V-A14B request overrides: ``boundary_ratio`` reaches the sampling params
(the denoiser's expert switch reads it) and ``flow_shift`` the scheduler's timesteps;
without them the server's values stay in effect. A rollout request keeps the
rollout scheduler, and a flow_shift that is not a positive finite number is
refused."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan2_2_T2V_A14B_Config
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.wan import Wan2_2_T2V_A14B_SamplingParam
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    request_model_kwargs,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines import wan_pipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    base,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    timestep_preparation as module,
)
from sglang.test.test_utils import CustomTestCase

_SERVER_SHIFT = Wan2_2_T2V_A14B_Config().flow_shift  # 12.0


def _stage_timesteps(
    flow_shift, steps=40, rollout=False, extra=(wan_pipeline.request_flow_shift,)
):
    args = SimpleNamespace(pipeline_config=Wan2_2_T2V_A14B_Config())
    with patch.object(base, "get_global_server_args", return_value=args):
        stage = module.TimestepPreparationStage(
            FlowUniPCMultistepScheduler(shift=_SERVER_SHIFT),
            prepare_extra_set_timesteps_kwargs=list(extra),
        )
    batch = Req(
        sampling_params=Wan2_2_T2V_A14B_SamplingParam(
            num_inference_steps=steps, flow_shift=flow_shift, rollout=rollout
        )
    )
    with patch.object(
        module, "get_local_torch_device", return_value=torch.device("cpu")
    ):
        stage.forward(batch, args)
    return batch.timesteps


def _scheduler_timesteps(shift, steps=40):
    scheduler = FlowUniPCMultistepScheduler(shift=_SERVER_SHIFT)
    scheduler.set_timesteps(steps, device="cpu", shift=shift)
    return scheduler.timesteps


class TestWan22RequestOverrides(CustomTestCase):
    def test_boundary_ratio_is_a_wan22_a14b_request_field(self):
        request = VideoGenerationsRequest(prompt="a fox in snow", boundary_ratio=0.9)
        kwargs = request_model_kwargs(request, Wan2_2_T2V_A14B_SamplingParam, "video")
        self.assertEqual(kwargs, {"boundary_ratio": 0.9})
        params = Wan2_2_T2V_A14B_SamplingParam(**kwargs)
        self.assertEqual(Req(sampling_params=params).boundary_ratio, 0.9)
        self.assertEqual(request_model_kwargs(request, SamplingParams, "video"), {})
        # Not sent: the checkpoint's boundary stays in effect.
        request = VideoGenerationsRequest(prompt="a fox in snow")
        self.assertEqual(
            request_model_kwargs(request, Wan2_2_T2V_A14B_SamplingParam, "video"), {}
        )
        # A JSON string is refused when the params are built, before any stage.
        request = VideoGenerationsRequest(prompt="a fox in snow", boundary_ratio="0.9")
        kwargs = request_model_kwargs(request, Wan2_2_T2V_A14B_SamplingParam, "video")
        with self.assertRaisesRegex(ValueError, "boundary_ratio"):
            Wan2_2_T2V_A14B_SamplingParam(**kwargs)

    def test_timesteps_follow_the_request_flow_shift(self):
        default = _stage_timesteps(None)
        self.assertTrue(torch.equal(default, _scheduler_timesteps(None)))
        # A request for 12.0, the server's default, gets the same schedule bit for bit.
        self.assertTrue(torch.equal(_stage_timesteps(12.0), default))
        shifted = _stage_timesteps(5.0)
        self.assertTrue(torch.equal(shifted, _scheduler_timesteps(5.0)))
        self.assertFalse(torch.equal(shifted, default))

    def test_rollout_request_keeps_the_rollout_scheduler(self):
        # Rollout maps the serving UniPC scheduler to flow-match Euler at the
        # server's shift, whose set_timesteps takes no shift: an unset
        # flow_shift leaves its schedule as without the override.
        rollout = _stage_timesteps(None, rollout=True)
        self.assertTrue(
            torch.equal(rollout, _stage_timesteps(None, rollout=True, extra=()))
        )
        self.assertFalse(torch.equal(rollout, _stage_timesteps(None)))
        with self.assertRaisesRegex(ValueError, "rollout"):
            _stage_timesteps(5.0, rollout=True)

    def test_flow_shift_must_be_a_positive_finite_number(self):
        for flow_shift in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(flow_shift=flow_shift):
                with self.assertRaisesRegex(ValueError, "flow_shift"):
                    _stage_timesteps(flow_shift)
        # An int is the same shift as its float.
        self.assertTrue(torch.equal(_stage_timesteps(5), _stage_timesteps(5.0)))

    def test_pipeline_passes_the_request_flow_shift(self):
        pipeline = wan_pipeline.WanPipeline.__new__(wan_pipeline.WanPipeline)
        for name in (
            "add_stage",
            "add_standard_text_encoding_stage",
            "add_standard_latent_preparation_stage",
            "add_standard_timestep_preparation_stage",
            "add_progressive_denoising_stage",
            "add_standard_decoding_stage",
        ):
            setattr(pipeline, name, MagicMock())
        args = SimpleNamespace(pipeline_config=Wan2_2_T2V_A14B_Config())
        with patch.object(base, "get_global_server_args", return_value=args):
            wan_pipeline.WanPipeline.create_pipeline_stages(pipeline, args)
        pipeline.add_standard_timestep_preparation_stage.assert_called_once_with(
            prepare_extra_kwargs=[wan_pipeline.request_flow_shift]
        )


if __name__ == "__main__":
    unittest.main()
