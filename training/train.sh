#!/bin/bash
# Train Bard Lite from scratch and export it into firmware/model (about 4 minutes on an
# Apple M3 MacBook). Needs an esp32-ai checkout (github.com/slvDev/esp32-ai) at $ESP32AI,
# default ~/esp32-ai, and the data from prepare_shakespeare.py.
#
# The plays are about 1.5 million tokens. A longer run showed held-out loss best at about
# 1,500 steps, rising after as the model starts memorising lines. So it stops at 1,600, and
# the last 300 steps train on the weights rounded to 4 bits, as the device has them.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/.."
ESP32AI=${ESP32AI:-$HOME/esp32-ai}
PY=$ESP32AI/.venv/bin/python
cd "$ESP32AI"
ESP32AI_DATA=data/bard2 ESP32AI_ALIGN_EOT=0 ESP32AI_QAT_STEPS=300 PYTHONPATH=src \
    $PY research/tinystories/train.py --arm ple --vocab 2048 --d-model 96 --n-layers 6 \
    --ple-dim 128 --target-core 1100000 --batch-size 16 --seq-len 256 --steps 1600 \
    --lr 1e-3 --warmup 100 --eval-every 100 --tag bard2
PYTHONPATH=src $PY -m research.tinystories.export ple-bard2-s0 --tokenizer data/bard2/vocab-2048/tokenizer.json
cp artifacts/tinystories/model.bin "$ROOT/firmware/model/model.bin"
cp data/bard2/vocab-2048/tokenizer.json "$ROOT/firmware/model/tokenizer.json"
$PY "$ROOT/tools/make_vocab_h.py" "$ROOT/firmware/model/tokenizer.json"
echo "exported to firmware/model/model.bin"
