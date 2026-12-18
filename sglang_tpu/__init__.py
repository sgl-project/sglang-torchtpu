# SPDX-License-Identifier: Apache-2.0
"""SGLang's TPU backend (torch_tpu) as an out-of-tree platform plugin.

This dist declares both TPU platform entry points (see README.md):
``SGLANG_PLATFORM=tpu_oot`` selects :class:`sglang_tpu.platform.TpuOOTPlatform`;
``tpu`` (:func:`activate_intree`) resolves to
:class:`sglang_tpu.tpu_platform.TpuSRTPlatform` and answers auto-discovery.
"""

import importlib.util
import logging
import os

os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")

logger = logging.getLogger(__name__)

__all__ = [
    "activate",
    "activate_intree",
    "ENTRY_POINT_NAME",
    "INTREE_ENTRY_POINT_NAME",
    "INTREE_PLATFORM_CLASS_PATH",
    "PLATFORM_CLASS_PATH",
]

ENTRY_POINT_NAME = "tpu_oot"
PLATFORM_CLASS_PATH = "sglang_tpu.platform:TpuOOTPlatform"

INTREE_ENTRY_POINT_NAME = "tpu"
INTREE_PLATFORM_CLASS_PATH = "sglang_tpu.tpu_platform:TpuSRTPlatform"


def activate():
    """Return the platform class path only when selected by name; the
    ``tpu`` entry point answers auto-discovery, and two answers are an error."""
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")
    if os.environ.get("SGLANG_PLATFORM") != ENTRY_POINT_NAME:
        return None

    # find_spec, not import: importing torch_tpu registers PJRT and takes the
    # libtpu lockfile, and activate() runs in every spawned process.
    try:
        torch_tpu_available = importlib.util.find_spec("torch_tpu") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        logger.debug("torch_tpu activation check failed.", exc_info=True)
        return None

    if not torch_tpu_available:
        logger.warning(
            "SGLANG_PLATFORM=%s was requested but torch_tpu is not importable.",
            ENTRY_POINT_NAME,
        )
        return None

    logger.info("TPU out-of-tree platform selected (%s).", PLATFORM_CLASS_PATH)
    return PLATFORM_CLASS_PATH


def activate_intree():
    """Return the mode-A platform class path whenever torch_tpu is installed."""
    from sglang_tpu._logging import get_logger

    # A child logger: the [TPU] prefix filter must not land on activate()'s logger.
    intree_logger = get_logger(f"{__name__}.intree")
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")
    # find_spec, as in activate().
    try:
        torch_tpu_available = importlib.util.find_spec("torch_tpu") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        intree_logger.debug("torch_tpu activation check failed.", exc_info=True)
        return None

    if not torch_tpu_available:
        return None

    intree_logger.info("TPU plugin detected (torch_tpu installable).")
    return INTREE_PLATFORM_CLASS_PATH
