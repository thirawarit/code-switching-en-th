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

"""Stage 2 - fine-tune the prepared multilingual ASR model.

Restores the aggregate-tokenizer ``.nemo`` produced by ``cs_asr.stages.prepare``,
wires up train/validation data, the optimizer, and (optionally) WandB logging via
NeMo's ``exp_manager``, then runs fine-tuning and serialises the trained model.

Run via ``./run.sh train`` (i.e. ``python -m cs_asr.stages.train``).
"""

import argparse
import logging
import os
from pathlib import Path
from typing import (Any, Dict, List, Optional, Sequence)

import lightning.pytorch as ptl
import nemo.collections.asr as nemo_asr
import wandb
from dotenv import load_dotenv
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer
from nemo.utils import exp_manager
from omegaconf import OmegaConf

from cs_asr.logging import setup_logging

logger: logging.Logger = logging.getLogger(__name__)

DEFAULT_INPUT_NEMO: str = "model/multi_cs.nemo"
DEFAULT_OUTPUT_NEMO: str = "model/multi_trained_cs.nemo"
DEFAULT_TRAIN_MANIFEST: str = "data/cs/train_cs_manifest.json"
DEFAULT_VAL_MANIFEST: str = "data/cs/test_cs_manifest.json"


def _decode_pieces(self: SentencePieceTokenizer, pieces: Sequence[str]) -> str:
    """Delegate ``decode_pieces`` to the underlying SentencePiece processor.

    NeMo's :class:`SentencePieceTokenizer` does not expose ``decode_pieces``, but
    the aggregate tokenizer's decode path relies on it; this shim forwards to the
    wrapped sentencepiece processor. It is bound onto the class below so every
    per-language tokenizer instance gains the method.

    Args:
        self: The :class:`SentencePieceTokenizer` the method is bound to.
        pieces: Subword pieces to join back into text.

    Returns:
        The decoded text for ``pieces``.
    """
    return self.tokenizer.decode_pieces(pieces)


# Patch in decode_pieces so the aggregate tokenizer can decode per-language pieces.
SentencePieceTokenizer.decode_pieces = _decode_pieces  # type: ignore[attr-defined]


def get_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the train stage.

    Defines the model I/O paths, manifest lists, optimization hyperparameters,
    and WandB options, each with the project defaults declared at module level.

    Returns:
        An :class:`argparse.ArgumentParser` populated with the train-stage flags.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Fine-tune the prepared multilingual code-switching ASR model.",
    )
    parser.add_argument(
        "--input-nemo",
        type=Path,
        default=Path(DEFAULT_INPUT_NEMO),
        help="Path to the prepared .nemo model to restore.",
    )
    parser.add_argument(
        "--output-nemo",
        type=Path,
        default=Path(DEFAULT_OUTPUT_NEMO),
        help="Destination path for the fine-tuned .nemo model.",
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        nargs="+",
        default=[DEFAULT_TRAIN_MANIFEST],
        help="One or more training manifest paths.",
    )
    parser.add_argument(
        "--val-manifest",
        type=str,
        nargs="+",
        default=[DEFAULT_VAL_MANIFEST],
        help="One or more validation manifest paths.",
    )
    parser.add_argument("--max-epochs", type=int, default=100, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument(
        "--val-batch-size", type=int, default=32, help="Validation batch size."
    )
    parser.add_argument(
        "--devices",
        type=int,
        nargs="+",
        default=[0],
        help="GPU device indices to train on (VPS exposes index 0 only).",
    )
    parser.add_argument("--lr", type=float, default=0.01, help="Peak learning rate.")
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation batches."
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=20.0,
        help="Maximum audio duration (seconds) for training samples.",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Dataloader worker processes."
    )
    parser.add_argument(
        "--log-every-n-steps", type=int, default=10, help="Trainer logging interval."
    )
    parser.add_argument("--wandb-project", type=str, default="multilang_asr")
    parser.add_argument("--wandb-entity", type=str, default="skyai-personal")
    parser.add_argument("--wandb-name", type=str, default="dryrun-2026-06-22")
    parser.add_argument("--wandb-dir", type=Path, default=Path("./wandb/"))
    parser.add_argument(
        "--no-wandb",
        dest="use_wandb",
        action="store_false",
        help="Disable WandB logging.",
    )
    parser.set_defaults(use_wandb=True)
    return parser


def build_trainer(args: argparse.Namespace) -> ptl.Trainer:
    """Construct the PyTorch Lightning trainer.

    Args:
        args: Parsed command-line arguments.

    Returns:
        A configured :class:`lightning.pytorch.Trainer`.
    """
    trainer: ptl.Trainer = ptl.Trainer(
        devices=args.devices,
        accelerator="gpu",
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.grad_accum,
        precision=32,
        enable_checkpointing=False,
        logger=False,
        log_every_n_steps=args.log_every_n_steps,
        enable_progress_bar=True,
        check_val_every_n_epoch=1,
    )
    return trainer


def main(args: argparse.Namespace) -> None:
    """Run the fine-tuning stage end to end.

    Restores the prepared model, sets up the train/validation data, optimizer,
    and (optional) WandB logging, fits the model with the Lightning trainer, and
    serialises the result.

    Args:
        args: Parsed command-line arguments from :func:`get_parser`.

    Side Effects:
        Writes a session log under ``./logs/``, NeMo ``exp_manager`` artifacts
        under ``experiments/multi/``, and the fine-tuned model to
        ``args.output_nemo``; requires a GPU.
    """
    setup_logging()
    load_dotenv("./.env")

    logger.info("Restoring model from: %s", args.input_nemo)
    asr_model: nemo_asr.models.EncDecRNNTBPEModel = (
        nemo_asr.models.EncDecRNNTBPEModel.restore_from(restore_path=str(args.input_nemo))
    )

    sp_tokenizer: SentencePieceTokenizer = asr_model.tokenizer.tokenizers_dict["th"]
    has_decode_pieces: bool = hasattr(sp_tokenizer.tokenizer, "decode_pieces")
    logger.info("Thai tokenizer wrapper type: %s", type(sp_tokenizer))
    logger.info("Underlying SP processor type: %s", type(sp_tokenizer.tokenizer))
    logger.info("Underlying processor has decode_pieces: %s", has_decode_pieces)
    logger.info("Tokenizer config:\n%s", OmegaConf.to_yaml(asr_model.cfg.tokenizer))

    trainer: ptl.Trainer = build_trainer(args)
    asr_model.set_trainer(trainer)

    train_ds: Dict[str, Any] = {
        "manifest_filepath": list(args.train_manifest),
        "sample_rate": 16_000,
        "batch_size": args.batch_size,
        "fused_batch_size": args.batch_size,
        "shuffle": True,
        "max_duration": args.max_duration,
        "pin_memory": True,
        "is_tarred": False,
        "num_workers": args.num_workers,
    }
    asr_model.setup_training_data(train_data_config=train_ds)

    validation_ds: Dict[str, Any] = {
        "manifest_filepath": list(args.val_manifest),
        "sample_rate": 16_000,
        "batch_size": args.val_batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
    }
    asr_model.setup_multiple_validation_data(val_data_config=validation_ds)

    optimizer_conf: Dict[str, Any] = {
        "name": "adamw",
        "lr": args.lr,
        "betas": [0.9, 0.98],
        "weight_decay": 0,
        "sched": {
            "name": "CosineAnnealing",
            "warmup_steps": None,
            "warmup_ratio": 0.10,
            "min_lr": 1e-6,
        },
    }
    asr_model.setup_optimization(optimizer_conf)

    asr_model.wer.log_predictions = False
    # Set to True to also track the evaluation loss.
    asr_model.compute_eval_loss = False

    wandb_logged_in: bool = False
    if args.use_wandb:
        wandb_logged_in = bool(wandb.login(key=os.getenv("WANDB_API_KEY")))

    config: exp_manager.ExpManagerConfig = exp_manager.ExpManagerConfig(
        exp_dir="experiments/multi/",
        name="ASR-Model-multi",
        checkpoint_callback_params=exp_manager.CallbackParams(
            monitor="val_wer",
            mode="min",
            always_save_nemo=True,
            save_best_model=True,
        ),
        create_wandb_logger=wandb_logged_in,
        wandb_logger_kwargs={
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.wandb_name,
            "mode": "online",
            "dir": str(args.wandb_dir),
            "sync_tensorboard": False,
        },
    )
    structured_config: Any = OmegaConf.structured(config)
    exp_manager.exp_manager(trainer, structured_config)

    # Monkey-patch tokens_to_text to log a sample and default the language id.
    original_fn: Any = asr_model.tokenizer.tokens_to_text

    def debug_tokens_to_text(tokens: List[Any], lang_id: Optional[str] = None) -> str:
        """Wrap ``tokens_to_text`` to log a sample and default the language id.

        Args:
            tokens: Token ids to convert back to text.
            lang_id: Language key for the aggregate tokenizer; defaults to ``"en"``.

        Returns:
            The decoded text from the wrapped ``tokens_to_text``.
        """
        logger.debug("tokens sample: %s", tokens[:5])
        lang: str = lang_id or "en"
        return original_fn(tokens, lang)

    asr_model.tokenizer.tokens_to_text = debug_tokens_to_text

    trainer.fit(asr_model)

    output_nemo: Path = args.output_nemo
    output_nemo.parent.mkdir(parents=True, exist_ok=True)
    asr_model.save_to(str(output_nemo))
    logger.info("Saved fine-tuned model to: %s", output_nemo)


if __name__ == "__main__":
    main(get_parser().parse_args())
