"""Graph runners that platforms supply for vision encoders.

A vision encoder that can run through a graph runner (captured graphs, a
compiled bucketed runner, ...) builds it with :func:`create_vision_graph_runner`,
naming its model kind and the device type it selects on. A platform plugin adds
its own runners with :func:`register_vision_graph_runner` from
``init_backend()``, which runs before any model is built. A (model kind, device
type) pair nobody registered keeps the in-tree choice the encoder passes as
``default``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch

# Called with the encoder at the end of its construction; returns the runner, or
# None to leave the encoder on its own forward. A runner class whose constructor
# takes the encoder is one.
VisionGraphRunnerFactory = Callable[[torch.nn.Module], Optional[Any]]

_FACTORIES: dict[tuple[str, str], VisionGraphRunnerFactory] = {}


def register_vision_graph_runner(
    model_kind: str, device_type: str, factory: VisionGraphRunnerFactory
) -> None:
    """Make ``factory`` build the graph runner of ``model_kind`` encoders on
    ``device_type``, in place of the in-tree default.

    ``model_kind`` is the name the encoder passes to
    :func:`create_vision_graph_runner` (by convention its model module's name).
    A later registration for the same pair replaces the earlier one.
    """
    _FACTORIES[(model_kind, device_type)] = factory


def create_vision_graph_runner(
    model_kind: str,
    encoder: torch.nn.Module,
    *,
    device_type: str,
    default: Optional[VisionGraphRunnerFactory] = None,
) -> Optional[Any]:
    """Build ``encoder``'s graph runner.

    Uses the factory registered for (``model_kind``, ``device_type``), else
    ``default``. Returns None when there is neither or the factory declines.
    """
    factory = _FACTORIES.get((model_kind, device_type), default)
    return None if factory is None else factory(encoder)
