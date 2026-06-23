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

"""Stage 1 - prepare a multilingual ASR model with an aggregate tokenizer.

Loads a pretrained Conformer-Transducer (RNNT) checkpoint, swaps its single
tokenizer for a NeMo *aggregate* tokenizer composed of one BPE tokenizer per
language (English + Thai), and serialises the result to a ``.nemo`` file ready
for fine-tuning by ``cs_asr.stages.train``.

Run via ``./run.sh prepare`` (i.e. ``python -m cs_asr.stages.prepare``).
"""

import argparse
import logging
from pathlib import Path

import nemo.collections.asr as nemo_asr
from omegaconf import (DictConfig, OmegaConf)

from cs_asr.compat import patch_torch_load
from cs_asr.logging import setup_logging
from cs_asr.tokenizer import build_aggregate_tokenizer_cfg

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_PRETRAINED_MODEL: str = "stt_en_conformer_transducer_large"
DEFAULT_EN_TOKENIZER_DIR: str = "tokenizers/en/tokenizer_spe_bpe_v1024"
DEFAULT_TH_TOKENIZER_DIR: str = "tokenizers/th/tokenizer_spe_bpe_v1024"
DEFAULT_OUTPUT_NEMO: str = "model/multi_cs.nemo"


def get_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the prepare stage.

    Defines the pretrained-model name, the per-language tokenizer directories,
    and the output ``.nemo`` path, each with the project defaults declared at
    module level.

    Returns:
        An :class:`argparse.ArgumentParser` populated with the prepare-stage flags.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Prepare a multilingual ASR model with an aggregate (per-language) tokenizer.",
    )
    parser.add_argument(
        "--pretrained-model",
        type=str,
        default=DEFAULT_PRETRAINED_MODEL,
        help="Name of the pretrained NeMo RNNT (Transducer) checkpoint to load.",
    )
    parser.add_argument(
        "--en-tokenizer-dir",
        type=Path,
        default=Path(DEFAULT_EN_TOKENIZER_DIR),
        help="Directory of the English SentencePiece BPE tokenizer.",
    )
    parser.add_argument(
        "--th-tokenizer-dir",
        type=Path,
        default=Path(DEFAULT_TH_TOKENIZER_DIR),
        help="Directory of the Thai SentencePiece BPE tokenizer.",
    )
    parser.add_argument(
        "--output-nemo",
        type=Path,
        default=Path(DEFAULT_OUTPUT_NEMO),
        help="Destination path for the prepared .nemo model.",
    )
    return parser


def main(args: argparse.Namespace) -> None:
    """Run the prepare stage end to end.

    Loads the pretrained RNNT model, swaps its tokenizer for the aggregate
    (en + th) config, and serialises the result.

    Args:
        args: Parsed command-line arguments from :func:`get_parser`.

    Side Effects:
        Downloads the pretrained checkpoint on first use, writes a session log
        under ``./logs/``, and saves the prepared model to ``args.output_nemo``.
    """
    setup_logging()
    patch_torch_load()

    logger.info("Loading pretrained model: %s", args.pretrained_model)
    asr_model: nemo_asr.models.EncDecRNNTBPEModel = (
        nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(model_name=args.pretrained_model)
    )
    logger.info("Original tokenizer config:\n%s", OmegaConf.to_yaml(asr_model.cfg.tokenizer))

    new_tokenizer_cfg: DictConfig = build_aggregate_tokenizer_cfg(
        en_tokenizer_dir=args.en_tokenizer_dir,
        th_tokenizer_dir=args.th_tokenizer_dir,
    )
    logger.info("New aggregate tokenizer config:\n%s", OmegaConf.to_yaml(new_tokenizer_cfg))

    # For aggregate tokenizers, change_vocabulary takes the agg DictConfig
    # (``{type: agg, langs: {...}}``) as ``new_tokenizer_dir`` and ``new_tokenizer_type="agg"``.
    asr_model.change_vocabulary(
        new_tokenizer_dir=new_tokenizer_cfg,
        new_tokenizer_type="agg",
    )

    output_nemo: Path = args.output_nemo
    output_nemo.parent.mkdir(parents=True, exist_ok=True)
    asr_model.save_to(str(output_nemo))
    logger.info("Saved prepared model to: %s", output_nemo)


if __name__ == "__main__":
    main(get_parser().parse_args())
