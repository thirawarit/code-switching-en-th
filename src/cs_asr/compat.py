# Copyright (c) 2026, Thirawarit P.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch compatibility shims for the code-switching ASR-training scripts.

PyTorch >= 2.6 changed the default of :func:`torch.load` to
``weights_only=True``, which refuses to unpickle the config/objects embedded in
NeMo ``.nemo`` checkpoints and raises an ``UnpicklingError`` during
``restore_from`` / ``from_pretrained``. Trusted local checkpoints need the full
(``weights_only=False``) load, so this module patches the default back.
"""

import functools
import logging
from typing import (Any, Callable)

import torch

logger: logging.Logger = logging.getLogger(__name__)

_PATCHED: bool = False


def patch_torch_load() -> None:
    """Default :func:`torch.load` to ``weights_only=False``.

    NeMo's checkpoint restore unpickles non-tensor objects (model config,
    tokenizer state), which the PyTorch >= 2.6 ``weights_only=True`` default
    rejects. This wraps ``torch.load`` so callers that don't pass
    ``weights_only`` get the full load. Idempotent — patches at most once.

    Side Effects:
        Replaces ``torch.load`` with a wrapper for the lifetime of the process.
    """
    global _PATCHED
    if _PATCHED:
        return

    original_load: Callable[..., Any] = torch.load

    @functools.wraps(original_load)
    def _load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _load  # type: ignore[assignment]
    _PATCHED = True
    logger.info("Patched torch.load to default weights_only=False.")
