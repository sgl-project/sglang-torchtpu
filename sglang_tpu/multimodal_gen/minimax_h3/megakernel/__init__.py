# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3's DiT block stack as one Pallas megakernel call per forward.

- ``reference``: the specification (plain JAX) and the operands' layout.
- ``kernel``: the Pallas implementation of all 50 blocks of a forward in one
  ``pallas_call``, the Ulysses exchange by remote DMA inside it; ``stack``'s
  options (each off by default, which keeps the program unchanged) are
  listed in its docstring.
- ``tiling``: its tile sizes; ``bounds``: the layers whose q/k norm weights
  bound every score (the fixed-max softmax), without JAX.
- ``op``: the torch op over the Ulysses group, its tilings, levers and
  static structures; ``pack``: its operands from sglang's DiT (torch).
- ``layout``: constants the JAX and torch sides share.

This module imports neither JAX nor the kernel.
"""
