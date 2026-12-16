---
title: ESP32 Bard Lite
emoji: 🎭
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
license: mit
models:
- jmclean/esp32-bard-lite
short_description: Shakespeare scenes from a 1.5 MB model, as on an ESP32
---

Try [ESP32 Bard Lite](https://huggingface.co/jmclean/esp32-bard-lite) in your browser: a 2.9-million-parameter model, trained from scratch on Shakespeare's plays, writes a new scene. The page loads the board's own `model.bin` (kept here as base64 text, `model.bin.b64`, so the Space serves it itself) and runs the same 4-bit arithmetic in JavaScript (`bard.js`, a port of the board's `llm.h`), so a seed writes the same scene as the C code. Tick "At the board's speed" to see it at an M5Stack CoreS3's 23 tokens a second.

The code for the board is at [justinmclean/esp32-bard-lite](https://github.com/justinmclean/esp32-bard-lite). Add `?check` to the page's address to compare five scenes with the C code's, token for token.
