# SPDX-License-Identifier: Apache-2.0
"""SGLang's TPU backend (torch_tpu) as an out-of-tree platform plugin.

This dist declares both TPU platform entry points (see README.md):
``tpu_oot`` (:func:`activate`) resolves to
:class:`sglang_tpu.platform.TpuOOTPlatform` and answers auto-discovery;
``SGLANG_PLATFORM=tpu`` (:func:`activate_intree`) selects the legacy in-tree
:class:`sglang_tpu.tpu_platform.TpuSRTPlatform` fallback.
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
    """Return the mode-B platform class path on auto-discovery or when named."""
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")
    selected = os.environ.get("SGLANG_PLATFORM")
    if selected not in (None, "", ENTRY_POINT_NAME):
        return None

    # find_spec, not import: importing torch_tpu registers PJRT and takes the
    # libtpu lockfile, and activate() runs in every spawned process.
    try:
        torch_tpu_available = importlib.util.find_spec("torch_tpu") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        logger.debug("torch_tpu activation check failed.", exc_info=True)
        return None

    if not torch_tpu_available:
        if selected == ENTRY_POINT_NAME:
            logger.warning(
                "SGLANG_PLATFORM=%s was requested but torch_tpu is not importable.",
                ENTRY_POINT_NAME,
            )
        return None

    logger.info("TPU out-of-tree platform selected (%s).", PLATFORM_CLASS_PATH)
    return PLATFORM_CLASS_PATH


def activate_intree():
    """Return the mode-A platform class path only when selected by name;
    ``tpu_oot`` answers auto-discovery, and two answers are an error."""
    os.environ.setdefault("TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS", "1")
    if os.environ.get("SGLANG_PLATFORM") != INTREE_ENTRY_POINT_NAME:
        return None

    from sglang_tpu._logging import get_logger

    # A child logger: the [TPU] prefix filter must not land on activate()'s logger.
    intree_logger = get_logger(f"{__name__}.intree")

    # find_spec, as in activate().
    try:
        torch_tpu_available = importlib.util.find_spec("torch_tpu") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        intree_logger.debug("torch_tpu activation check failed.", exc_info=True)
        return None

    if not torch_tpu_available:
        intree_logger.warning(
            "SGLANG_PLATFORM=%s was requested but torch_tpu is not importable.",
            INTREE_ENTRY_POINT_NAME,
        )
        return None

    intree_logger.info("TPU plugin detected (torch_tpu installable).")
    return INTREE_PLATFORM_CLASS_PATH
