# SPEC.md — Multilingual Code-Switching ASR Training

## 1. Goal

Produce a fine-tuned NeMo Conformer-**Transducer (RNNT)** ASR model that transcribes
**code-switching English + Thai** speech, using a NeMo **aggregate tokenizer** (one
SentencePiece BPE tokenizer per language rather than a single shared vocabulary).

This is the **training stage** of a larger pipeline:

```
../code-switching-get-data      download LibriSpeech / GigaSpeech
        │
../code-switching-creation      synthesize code-switching audio + NeMo manifests
        │
   (this project)               train the multilingual ASR model
```

## 2. Inputs and outputs

| Kind        | Path                                                       | Notes                                      |
| ----------- | ---------------------------------------------------------- | ------------------------------------------ |
| Input model | pretrained `stt_en_conformer_transducer_large`             | downloaded by NeMo `from_pretrained`       |
| Tokenizers  | `tokenizers/en/...`, `tokenizers/th/...` (`spe_bpe_v1024`) | built by `process_asr_text_tokenizer.py`   |
| Manifests   | `data/cs/train_cs_manifest.json`, `.../test_cs_manifest.json` | from `../code-switching-creation`       |
| Stage-1 out | `model/multi_cs.nemo`                                       | pretrained model + aggregate tokenizer     |
| Stage-2 out | `model/multi_trained_cs.nemo`                              | fine-tuned model                            |
| Logs        | `./logs/log-[datetime].txt`                                | per-session, Bangkok timezone              |

## 3. Design — two coupled stages

Both stages are dispatched via `./run.sh <stage>` and exposed as Python entrypoints with a
`get_parser()` / `main(args)` pair (all paths and hyperparameters are CLI flags).

### Stage 1 — `prepare` (`cs_asr.stages.prepare`)

1. `EncDecRNNTBPEModel.from_pretrained(--pretrained-model)`.
2. `build_aggregate_tokenizer_cfg()` → `{type: agg, langs: {en: {dir,type}, th: {dir,type}}}`.
3. `change_vocabulary(new_tokenizer_dir=<agg DictConfig>, new_tokenizer_type="agg")`.
4. `save_to(--output-nemo)` (default `model/multi_cs.nemo`).

### Stage 2 — `train` (`cs_asr.stages.train`)

1. `EncDecRNNTBPEModel.restore_from(--input-nemo)`.
2. Patch `SentencePieceTokenizer.decode_pieces` (see §4).
3. Configure train/val data, AdamW + CosineAnnealing optimizer, Lightning `Trainer`.
4. NeMo `exp_manager` with optional WandB logging (`--no-wandb` to disable).
5. `trainer.fit(asr_model)` → `save_to(--output-nemo)` (default `model/multi_trained_cs.nemo`).

## 4. Key technical decisions

- **RNNT throughout.** Both stages use `EncDecRNNTBPEModel`. The pretrained checkpoint must be
  a Transducer (`stt_en_conformer_transducer_large`), **not** a CTC checkpoint — mixing a CTC
  checkpoint into the RNNT class is invalid and was a prior bug.
- **Aggregate tokenizer as DictConfig.** `change_vocabulary` receives the agg cfg object as
  `new_tokenizer_dir`, not a filesystem path; `new_tokenizer_type="agg"`.
- **`decode_pieces` shim.** NeMo's `SentencePieceTokenizer` lacks `decode_pieces`, but the
  aggregate tokenizer's per-language decode path requires it. `cs_asr.stages.train` monkey-patches it to
  delegate to the underlying sentencepiece processor. Required for restore/eval to work.
- **NeMo installed separately.** `nemo_toolkit[asr]` is heavy and is installed on the GPU host
  (`pip install nemo_toolkit[asr]`); it is intentionally not pinned in `requirements.txt`.

## 5. Tokenizer prerequisite

Per-language BPE tokenizers are built with the upstream NeMo helper before stage 1:

```bash
python process_asr_text_tokenizer.py --manifest=<train.json> \
    --data_root=tokenizers/en --vocab_size=1024 --tokenizer=spe --spe_type=bpe
```

## 6. Run target & environment

- GPU `prepare`/`train` run on the Linux VPS (H100, **GPU index 0 only**); pass `--devices 0`.
- The local Mac (Apple M4 Pro, MPS) is for editing, `prepare`, and dry-runs only.
- Scripts stay **Python 3.10-compatible** (local) as well as 3.12 (VPS).
- `WANDB_API_KEY` via `.env` (dotenv); `--no-wandb` disables logging.

## 7. Conventions (per repo-wide `../CLAUDE.md`)

- Full `typing` annotations; `pathlib.Path` for filesystem paths; bracketed multi-imports.
- Logging via `cs_asr.logging.setup_logging()` (asctime/levelname/name/lineno/message, Asia/Bangkok,
  `%Y-%m-%d %H:%M:%S`); never `print`.
- `mypy .` clean (uses `mypy.ini`). Bash `run.sh` sets up the venv and runs the stages.
- Git branch is `claude-[model-name]`; `.gitignore` excludes Claude files, secrets, and
  input/output/log/model artifacts.

## 8. Out of scope

- Downloading source corpora and synthesizing code-switching data (handled by the sibling
  projects above).
- Inference/serving of the trained model.
- Any automated test suite (validation is `py_compile` + `run.sh <stage> -h` locally; full
  runs are GPU-host only).
