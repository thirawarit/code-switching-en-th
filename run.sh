#!/usr/bin/env bash
set -euo pipefail

# Resolve the project root (directory of this script).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"

usage() {
  cat <<'EOF'
Usage: ./run.sh <stage> [args...]

Stages:
  prepare   Stage 1 - load a pretrained RNNT Conformer, swap in an aggregate
            (en + th) BPE tokenizer, and save model/multi_cs.nemo
            (cs_asr.stages.prepare).
  train     Stage 2 - restore the prepared .nemo and fine-tune it, saving
            model/multi_trained_cs.nemo (cs_asr.stages.train).

All trailing args are forwarded to the chosen stage. Examples:
  ./run.sh prepare --pretrained-model stt_en_conformer_transducer_large \
      --en-tokenizer-dir tokenizers/en/tokenizer_spe_bpe_v1024 \
      --th-tokenizer-dir tokenizers/th/tokenizer_spe_bpe_v1024 \
      --output-nemo model/multi_cs.nemo
  ./run.sh train --input-nemo model/multi_cs.nemo \
      --train-manifest data/cs/train_cs_manifest.json \
      --val-manifest data/cs/test_cs_manifest.json \
      --devices 0 --max-epochs 100
EOF
}

if [ "$#" -lt 1 ]; then
  usage
  exit 1
fi

STAGE="$1"
shift

case "$STAGE" in
  prepare) MODULE="cs_asr.stages.prepare" ;;
  train)   MODULE="cs_asr.stages.train" ;;
  -h|--help) usage; exit 0 ;;
  *) echo "Unknown stage: $STAGE" >&2; usage; exit 1 ;;
esac

# Create and activate the virtual environment, installing pinned deps once.
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

# NeMo (nemo_toolkit[asr]) is heavy and installed separately on the GPU host;
# it is intentionally not pinned in requirements.txt.

# The cs_asr package lives under src/; expose it for `python -m` dispatch.
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

exec python -m "$MODULE" "$@"
