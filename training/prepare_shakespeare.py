#!/usr/bin/env python3
"""Turn Shakespeare's plays into training data for the esp32-ai trainer.

    $ESP32AI/.venv/bin/python training/prepare_shakespeare.py data/complete.txt $ESP32AI/data/bard2

complete.txt is the plays from Project Gutenberg's Complete Works (public domain), made by
training/get_data.sh and convert_complete_works.py.

The text is speeches: a name and a colon on one line, then the lines spoken, then a blank
line. It is cut into pieces of a few whole speeches each (up to about 600 characters), each
ending with the end token, so the model learns to start a scene at a speech and the device
can begin writing straight after the end token. A new byte-level BPE tokeniser (2,048
tokens) is learnt from the text. The last 5% of the text (the final plays) is held out for
validation, so memorising lines shows as a gap between training and validation loss.
"""
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB = 2048
PIECE = 600                                 # characters, roughly: a few speeches
EOT = "<|endoftext|>"


def pieces(text):
    speeches = [s.strip("\n") for s in text.split("\n\n") if s.strip()]
    out, cur = [], ""
    for s in speeches:
        if cur and len(cur) + len(s) > PIECE:
            out.append(cur)
            cur = ""
        cur = cur + s + "\n\n" if cur else s + "\n\n"
    if cur:
        out.append(cur)
    return out


def main():
    src, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    text = src.read_text(encoding="utf-8")
    cut = int(len(text) * 0.95)
    cut = text.rfind("\n\n", 0, cut) + 2      # at a speech boundary
    train_text, val_text = text[:cut], text[cut:]
    out = out_root / f"vocab-{VOCAB}"
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([train_text], trainer=trainer)
    tok.save(str(out / "tokenizer.json"))
    eot = tok.token_to_id(EOT)

    for name, part in (("train", train_text), ("val", val_text)):
        ps = pieces(part)
        ids = []
        for enc in tok.encode_batch(ps):
            ids.extend(enc.ids)
            ids.append(eot)
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(out / f"{name}.bin")
        print(f"{name}: {len(ps):,} pieces, {len(arr):,} tokens ({len(part) / len(arr):.2f} bytes a token)")
    print(f"end token {eot}; wrote {out}")


if __name__ == "__main__":
    main()
