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

"""Aggregate-tokenizer configuration helpers.

NeMo's *aggregate* tokenizer composes one tokenizer per language. This module
builds the ``{type: agg, langs: {...}}`` config consumed by
``EncDecRNNTBPEModel.change_vocabulary(..., new_tokenizer_type="agg")``.
"""

from pathlib import Path
from typing import Dict

from omegaconf import (DictConfig, OmegaConf)


def build_aggregate_tokenizer_cfg(
    en_tokenizer_dir: Path,
    th_tokenizer_dir: Path,
) -> DictConfig:
    """Build the NeMo aggregate-tokenizer config from per-language BPE directories.

    Args:
        en_tokenizer_dir: Directory of the English BPE tokenizer.
        th_tokenizer_dir: Directory of the Thai BPE tokenizer.

    Returns:
        A :class:`~omegaconf.DictConfig` of the form
        ``{type: agg, langs: {en: {...}, th: {...}}}`` accepted by
        ``change_vocabulary`` with ``new_tokenizer_type="agg"``. It is passed as
        the ``new_tokenizer_dir`` argument (a config object, not a filesystem path).
    """
    langs: Dict[str, Dict[str, str]] = {
        "en": {"dir": str(en_tokenizer_dir), "type": "bpe"},
        "th": {"dir": str(th_tokenizer_dir), "type": "bpe"},
    }
    cfg: DictConfig = OmegaConf.create({"type": "agg", "langs": langs})
    return cfg
