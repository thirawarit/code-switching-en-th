# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Scope of this file

This project sits under a repo-wide `../CLAUDE.md` (mandatory code style, logging, git, and
interview/workflow conventions) and ships a `CLAUDE.local.md` (data layout, run target, env,
aggregate-tokenizer notes). Read both. This file documents only the **architecture** and
**commands** that require reading across files to understand — it does not repeat those.

## Layout

The code is a `src/cs_asr/` package run via `python -m` (dispatched by `run.sh`):

```
src/cs_asr/
  logging.py            # setup_logging() — Bangkok-tz session log file
  tokenizer.py          # build_aggregate_tokenizer_cfg() — the {type: agg, langs} builder
  stages/prepare.py     # stage 1 entrypoint (get_parser/main)
  stages/train.py       # stage 2 entrypoint (get_parser/main)
process_asr_text_tokenizer.py   # upstream NeMo CLI tool, stays at root, not in the package
```

## What this is

The ASR model-training stage of a multilingual (English + Thai) **code-switching** speech
pipeline. It turns a pretrained Conformer-**Transducer (RNNT)** checkpoint into a fine-tuned
NeMo model that recognises mixed en/th speech, using a NeMo **aggregate tokenizer** (one
SentencePiece BPE tokenizer per language rather than a single shared vocabulary).

It is one project in a larger pipeline of sibling directories: `../code-switching-get-data`
(download LibriSpeech/GigaSpeech) → `../code-switching-creation` (synthesize code-switching
audio + manifests) → **this project** (train the ASR model). The sibling
`../code-switching-creation` is the canonical reference for the shared conventions and was
mirrored here (its `cs_logging.py` became `cs_asr/logging.py`; `run.sh`, `mypy.ini`,
`.gitignore`).

## Architecture: a two-stage flow that must stay type-consistent

Everything runs through `./run.sh <stage>`. The two stages are coupled by a `.nemo` artifact
and by the model class — getting either wrong is the main failure mode.

1. **`prepare`** (`cs_asr.stages.prepare`): `from_pretrained` an RNNT checkpoint →
   `build_aggregate_tokenizer_cfg()` (in `cs_asr.tokenizer`) produces
   `{type: agg, langs: {en, th}}` →
   `change_vocabulary(new_tokenizer_dir=<that DictConfig>, new_tokenizer_type="agg")` swaps
   the vocabulary → `save_to(model/multi_cs.nemo)`. The agg cfg is passed as a `DictConfig`,
   not a directory path; this is the contract NeMo's agg path expects.

2. **`train`** (`cs_asr.stages.train`): `restore_from(model/multi_cs.nemo)` → set up
   train/val data, AdamW + CosineAnnealing, optional WandB via NeMo `exp_manager` →
   `trainer.fit` → `save_to(model/multi_trained_cs.nemo)`.

**Invariant — RNNT everywhere.** Both stages must use `EncDecRNNTBPEModel`. A prior bug
loaded a CTC checkpoint (`stt_en_conformer_ctc_large`) into the RNNT class; the default is
now `stt_en_conformer_transducer_large`. Do not reintroduce a CTC checkpoint or class.

**The `decode_pieces` monkey-patch.** `cs_asr.stages.train` patches
`SentencePieceTokenizer.decode_pieces` to delegate to the underlying sentencepiece processor.
NeMo's wrapper omits this method, but the aggregate tokenizer's per-language decode path
calls it — without the patch, decode fails at restore/eval time. Keep it.

`process_asr_text_tokenizer.py` is the upstream NeMo helper (Apache-licensed, largely
unmodified) that builds the per-language BPE tokenizers consumed by `prepare`. It is a CLI
utility, not part of the train flow.

## Commands

```bash
./run.sh prepare [args]   # stage 1 -> model/multi_cs.nemo
./run.sh train   [args]   # stage 2 -> model/multi_trained_cs.nemo
./run.sh <stage> -h       # full flag list for a stage
```

`run.sh` bootstraps `.venv` and `pip install -r requirements.txt` on first run, sets
`PYTHONPATH=src`, then `exec`s `python -m cs_asr.stages.<stage>`, forwarding all trailing
args. **NeMo is not in `requirements.txt`** — it is heavy and installed separately on the
GPU host (`pip install nemo_toolkit[asr]`), which also provides torch/omegaconf/hydra.

Build the per-language tokenizers (prerequisite for `prepare`):

```bash
python process_asr_text_tokenizer.py --manifest=<train.json> \
    --data_root=tokenizers/en --vocab_size=1024 --tokenizer=spe --spe_type=bpe
```

Typecheck (per `../CLAUDE.md`, run after a series of changes):

```bash
mypy .          # uses mypy.ini (python 3.10, ignore_missing_imports)
```

There is no test suite. Validate changes that don't need a GPU with
`python3.10 -m py_compile src/cs_asr/**/*.py` (or `compileall src`) and a
`./run.sh <stage> -h` smoke check. GPU `prepare`/`train` runs happen on the VPS — see
`CLAUDE.local.md`.

## Conventions specific to this project

- Each Python entrypoint exposes `get_parser() -> argparse.ArgumentParser` and `main(args)`;
  there are **no hardcoded paths/hyperparameters** — everything is a flag with a default.
- Call `setup_logging()` (from `cs_asr.logging`) at the top of every `main`; log via
  `logging`, never `print`. It writes `./logs/log-[datetime].txt` with a Bangkok-tz formatter.
- Scripts must stay **Python 3.10-compatible** (local interpreter), not just 3.12 (VPS) —
  e.g. avoid nested same-quote f-strings.
