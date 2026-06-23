# code-switching — Multilingual (en + th) ASR Training

The **ASR model-training stage** of a multilingual code-switching speech pipeline. It
fine-tunes a pretrained NeMo Conformer-**Transducer (RNNT)** checkpoint into a model that
transcribes mixed **English + Thai** speech, using a NeMo **aggregate tokenizer** (one
SentencePiece BPE tokenizer per language rather than a single shared vocabulary).

This is one project in a larger pipeline of sibling directories:

```
../code-switching-get-data     download LibriSpeech / GigaSpeech
        │
../code-switching-creation     synthesize code-switching audio + NeMo manifests
        │
   (this project)              train the multilingual ASR model
```

Downloading source corpora, synthesizing code-switching data, and inference/serving are
**out of scope** here — they are handled by the sibling projects.

## Layout

```
src/cs_asr/
  logging.py            # setup_logging() — Bangkok-tz session log file
  tokenizer.py          # build_aggregate_tokenizer_cfg() — the {type: agg, langs} builder
  stages/prepare.py     # stage 1 entrypoint (get_parser/main)
  stages/train.py       # stage 2 entrypoint (get_parser/main)
process_asr_text_tokenizer.py   # upstream NeMo CLI tool to build per-language BPE tokenizers
run.sh                          # venv bootstrap + `python -m cs_asr.stages.<stage>` dispatch
```

## Two-stage flow

Everything runs through `./run.sh <stage>`. The two stages are coupled by a `.nemo` artifact
and the model class — both stages **must** use `EncDecRNNTBPEModel`.

| Stage     | Module                  | Input             | Output                        |
| --------- | ----------------------- | ----------------- | ----------------------------- |
| `prepare` | `cs_asr.stages.prepare` | pretrained RNNT   | `model/multi_cs.nemo`         |
| `train`   | `cs_asr.stages.train`   | `model/multi_cs.nemo` | `model/multi_trained_cs.nemo` |

**Stage 1 — `prepare`:** `from_pretrained` a Transducer checkpoint →
`build_aggregate_tokenizer_cfg()` produces `{type: agg, langs: {en, th}}` →
`change_vocabulary(new_tokenizer_dir=<that DictConfig>, new_tokenizer_type="agg")` swaps the
vocabulary → `save_to(model/multi_cs.nemo)`.

**Stage 2 — `train`:** `restore_from(model/multi_cs.nemo)` → patch
`SentencePieceTokenizer.decode_pieces` → set up train/val data, AdamW + CosineAnnealing,
optional WandB via NeMo `exp_manager` → `trainer.fit` → `save_to(model/multi_trained_cs.nemo)`.

### Key technical decisions

- **RNNT throughout.** The pretrained checkpoint must be a Transducer
  (`stt_en_conformer_transducer_large`), **not** a CTC checkpoint — mixing a CTC checkpoint
  into the RNNT class is invalid (a prior bug).
- **Aggregate tokenizer as a DictConfig.** `change_vocabulary` receives the agg cfg object as
  `new_tokenizer_dir` (not a filesystem path), with `new_tokenizer_type="agg"`.
- **`decode_pieces` shim.** NeMo's `SentencePieceTokenizer` lacks `decode_pieces`, but the
  aggregate tokenizer's per-language decode path needs it. `cs_asr.stages.train`
  monkey-patches it to delegate to the underlying sentencepiece processor. Required for
  restore/eval to work.

## Inputs and outputs

| Kind        | Path                                                          | Notes                                    |
| ----------- | ------------------------------------------------------------ | ---------------------------------------- |
| Input model | pretrained `stt_en_conformer_transducer_large`               | downloaded by NeMo `from_pretrained`     |
| Tokenizers  | `tokenizers/en/...`, `tokenizers/th/...` (`spe_bpe_v1024`)   | built by `process_asr_text_tokenizer.py` |
| Manifests   | `data/cs/train_cs_manifest.json`, `.../test_cs_manifest.json` | from `../code-switching-creation`        |
| Stage-1 out | `model/multi_cs.nemo`                                         | pretrained model + aggregate tokenizer   |
| Stage-2 out | `model/multi_trained_cs.nemo`                                | fine-tuned model                         |
| Logs        | `./logs/log-[datetime].txt`                                  | per-session, Bangkok timezone            |

## Setup

`run.sh` bootstraps `.venv` and `pip install -r requirements.txt` on first run, sets
`PYTHONPATH=src`, then `exec`s the chosen stage. No manual setup is needed beyond NeMo.

**NeMo is installed separately** — `nemo_toolkit[asr]` is heavy and installed on the GPU host;
it is intentionally not pinned in `requirements.txt`. Installing it also provides torch,
omegaconf, hydra, and the NeMo tokenizer utilities:

```bash
pip install nemo_toolkit[asr]
```

`WANDB_API_KEY` is read from `.env` via `python-dotenv`; pass `--no-wandb` to disable WandB
for dry-runs.

## Usage

```bash
./run.sh prepare [args]   # stage 1 -> model/multi_cs.nemo
./run.sh train   [args]   # stage 2 -> model/multi_trained_cs.nemo
./run.sh <stage> -h       # full flag list for a stage
```

### Build the per-language tokenizers (prerequisite for `prepare`)

```bash
python process_asr_text_tokenizer.py --manifest=<train.json> \
    --data_root=tokenizers/en --vocab_size=1024 --tokenizer=spe --spe_type=bpe
```

### Stage 1 — `prepare`

| Flag                  | Default                                 |
| --------------------- | --------------------------------------- |
| `--pretrained-model`  | `stt_en_conformer_transducer_large`     |
| `--en-tokenizer-dir`  | `tokenizers/en/tokenizer_spe_bpe_v1024` |
| `--th-tokenizer-dir`  | `tokenizers/th/tokenizer_spe_bpe_v1024` |
| `--output-nemo`       | `model/multi_cs.nemo`                   |

```bash
./run.sh prepare --pretrained-model stt_en_conformer_transducer_large \
    --en-tokenizer-dir tokenizers/en/tokenizer_spe_bpe_v1024 \
    --th-tokenizer-dir tokenizers/th/tokenizer_spe_bpe_v1024 \
    --output-nemo model/multi_cs.nemo
```

### Stage 2 — `train`

| Flag                  | Default                            |
| --------------------- | ---------------------------------- |
| `--input-nemo`        | `model/multi_cs.nemo`              |
| `--output-nemo`       | `model/multi_trained_cs.nemo`      |
| `--train-manifest`    | `data/cs/train_cs_manifest.json`   |
| `--val-manifest`      | `data/cs/test_cs_manifest.json`    |
| `--max-epochs`        | `100`                              |
| `--batch-size`        | `16`                               |
| `--val-batch-size`    | `32`                               |
| `--devices`           | `0`                                |
| `--lr`                | `0.01`                             |
| `--grad-accum`        | `1`                                |
| `--num-workers`       | `4`                                |
| `--log-every-n-steps` | `10`                               |
| `--wandb-project` / `--wandb-entity` / `--wandb-name` / `--wandb-dir` | WandB config |
| `--no-wandb`          | disable WandB logging              |

```bash
./run.sh train --input-nemo model/multi_cs.nemo \
    --train-manifest data/cs/train_cs_manifest.json \
    --val-manifest data/cs/test_cs_manifest.json \
    --devices 0 --max-epochs 100
```

## Run target

- **GPU `prepare`/`train` run on the Linux VPS** (H100, **GPU index 0 only**); pass
  `--devices 0`.
- The local Mac (Apple M4 Pro, MPS, 24 GB) is for editing, `prepare`, and dry-runs only — it
  cannot run the full GPU fine-tune.
- Scripts stay **Python 3.10-compatible** (local) as well as 3.12 (VPS) — avoid 3.12-only
  syntax such as nested same-quote f-strings.

## Development

There is no test suite. Validate non-GPU changes with:

```bash
mypy .                                       # uses mypy.ini (python 3.10, ignore_missing_imports)
python3.10 -m compileall src                 # syntax check
./run.sh <stage> -h                          # smoke check
```

## Conventions

- Each entrypoint exposes `get_parser() -> argparse.ArgumentParser` and `main(args)`; all
  paths and hyperparameters are CLI flags (no hardcoded constants).
- Call `setup_logging()` (from `cs_asr.logging`) at the top of every `main`; log via
  `logging`, never `print`. It writes `./logs/log-[datetime].txt` with a Bangkok-tz formatter
  (asctime / levelname / name / lineno / message, `%Y-%m-%d %H:%M:%S`).
- Full `typing` annotations; `pathlib.Path` for filesystem paths; bracketed multi-imports.
- Git branch is `claude-[model-name]`; `.gitignore` excludes Claude files, secrets, and
  data/tokenizer/model/log artifacts (example folders are kept).
