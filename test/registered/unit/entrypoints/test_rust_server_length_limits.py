import sys
from types import SimpleNamespace

import pytest

from sglang.srt.managers.utils import validate_input_length
from sglang.srt.rust_server import config as rust_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _scheduler(context_len: int, kv_capacity: int) -> SimpleNamespace:
    # TpWorker's limits in this fork.
    max_req_len = min(context_len - 1, kv_capacity - 1)
    return SimpleNamespace(max_req_len=max_req_len, max_req_input_len=max_req_len - 5)


@pytest.mark.parametrize("num_reserved_tokens", [0, 16])
@pytest.mark.parametrize("context_len, kv_capacity", [(8192, 1 << 20), (8192, 4096)])
def test_rust_limits_admit_what_the_scheduler_admits(
    context_len, kv_capacity, num_reserved_tokens
):
    """The Rust frontend's limits (upstream's units) take the same requests as
    this fork's Python frontend and scheduler: the longest prompt is the one
    the scheduler still takes, less the reserved slots, and a request may
    fill the whole context (prompt + reserved + max_new_tokens)."""
    scheduler = _scheduler(context_len, kv_capacity)
    max_req_len, max_req_input_len = rust_config._request_length_limits(
        scheduler, num_reserved_tokens
    )

    assert max_req_len == min(context_len, kv_capacity)
    longest = max_req_input_len + num_reserved_tokens
    for prompt_len, refused in ((longest, False), (longest + 1, True)):
        req = SimpleNamespace(origin_input_ids=[0] * prompt_len)
        error = validate_input_length(req, scheduler.max_req_input_len, False)
        assert (error is not None) is refused, prompt_len


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
