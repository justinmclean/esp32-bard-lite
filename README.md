# ESP32 Bard Lite

An AI keyboard: a small model on an M5Stack CoreS3 writes a new Shakespeare scene and
types it into your computer as a USB keyboard. Open any text editor, tap **Write a
scene**, and the lines appear as the model writes them. The model runs on the chip, with
no network and nothing installed on the computer: it just sees a keyboard.

| A scene | Another, with typing on |
|---|---|
| ![](docs/scene.png) | ![](docs/typing.png) |

```
KING HENRY:
Cassian, let me hear us, and think it not.
What man doth do, to whose dangerous tears
Dispatch ourselves, with my dukedom with me?
You must be, my lord, for this night, I am glad.

KING JOHN:
Lord Baster Francular Hish,
Which I can do aslease me for the field.

HOTSPUR:
That I may find me, I'll say to him.
```

The scenes are made up by a 1.5 MB model trained from scratch on Shakespeare's plays. They
sound like Shakespeare and keep to his layout, but they rarely make sense for long, and
about one word in 30 is invented.

No board? [Try it in your browser](https://huggingface.co/spaces/jmclean/esp32-bard-lite-demo):
the same model file and the same 4-bit arithmetic, in JavaScript. The page's source is in
`space/`.

## The model

The trained model is in this repo: **`firmware/model/model.bin`** (1.5 MB), with its
tokeniser `firmware/model/tokenizer.json`.

The same files, with a model card and the full-precision weights for fine-tuning
(`bard-lite.safetensors`, 11 MB), are on Hugging Face:
[jmclean/esp32-bard-lite](https://huggingface.co/jmclean/esp32-bard-lite).
`training/weights.py` turns those weights into a checkpoint training can start from.

`model.bin` is 4-bit weights in the layout from
[slvDev/esp32-ai](https://github.com/slvDev/esp32-ai). The inference code in
`firmware/src` (`llm.h`, `llm_s3.h` and `llm_s3_dot.S`) is from
[justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit `074f6bd`,
which adds the ESP32-S3's vector instructions, a quantised attention cache and the second
core: 7.2 tokens a second became 13. Redrawing only the line of text that changed,
instead of the whole page, took it to 23.

## How it works

- **A scene is text:** the device starts the model at its end-of-text token, the point
  where one piece of a play ends and the next begins, and the model writes speeches: a
  speaker's name and a colon, the lines, a blank line, the next speaker. It writes one token
  at a time, at about 23 tokens a second, up to 256 tokens (about 25 lines), or until
  it ends the scene itself.
- **Sampling:** each token is picked from the 40 likeliest at temperature 0.8, so every
  scene is different.
- **Typing:** the CoreS3's USB port shows up as a keyboard and a serial port at once
  (TinyUSB). Each token is typed as it is written, as a US keyboard would type it, with a
  Return for each new line.
- **The model** has 2.9 million parameters: 1.6 million are per-layer embeddings and 0.2
  million the token embedding, read straight from flash, and the 1.1 million in the
  transformer core (6 layers, width 96) do the work. Its tokeniser is its own: 2,048 tokens,
  byte-level BPE, learnt from the plays (a token is about 2.7 characters).
- **Trained on the plays** from Project Gutenberg's Complete Works of William Shakespeare:
  - `training/convert_complete_works.py` keeps the speeches (29,711 of them, by 928
    speakers, 4.4 MB) and drops everything else: title pages, cast lists, act and scene
    headings, stage directions, the sonnets and poems, and Project Gutenberg's licence text.
  - Curly quotes, dashes and accented letters become plain ones, as the CoreS3 types plain
    characters.
  - The speeches are cut into pieces of a few whole speeches (up to about 600 characters),
    each ending in the end-of-text token: 1.5 million tokens to train on.
  - The last 5% (The Winter's Tale and part of The Two Noble Kinsmen) is held out, to see
    when the model starts memorising lines instead of learning how they go.
- **When to stop:** a 5,000-step test run showed held-out loss best at about 1,500 steps,
  then rising as the model memorised. So training stops at 1,600 steps, and the last 300
  train on the weights rounded to 4 bits, as the device has them (quantisation-aware
  training).

### How good is it?

Checked on 12 scenes each, against a first version trained on tiny Shakespeare (1.1 MB of
the plays, a quarter as much), both measured against the complete works:

| | Tiny Shakespeare | Complete works |
|---|---|---|
| Words that aren't in Shakespeare | 10% | 3.6% |
| Runs of 8 words copied from the plays | 0 of 1,635 | 0 of 1,516 |

What still goes wrong:

- **It doesn't make sense.** Lines sound right, but the meaning wanders within a sentence
  or two.
- **Invented words.** About one word in 30 isn't in Shakespeare ("aslease", "bleedoms"),
  and names get blended ("Lord Baster Francular Hish").
- **Characters mix plays.** Kings from different histories meet, and Miranda (The Tempest)
  talks to Aaron (Titus Andronicus).

## Run it

Needs [PlatformIO](https://platformio.org). The USB port runs as a keyboard, not the usual
serial port, so to flash it first put the CoreS3 in download mode: hold the reset button for
about 3 seconds until the green LED lights. Then from `firmware/`:

```bash
pio run -t upload_model
```

```bash
pio run -t upload
```

Tap reset once to start it. The model goes into flash at 0x5A0000, in the `model`
partition in `partitions.csv`.

- **Typing starts off,** so a scene only appears on the CoreS3's screen. To have it typed,
  open a text editor, tap **Typing: off** to turn it on, tap **Write a scene**, and click
  into the editor during the 3-second countdown.
- **On a Mac,** the Keyboard Setup Assistant opens the first time the CoreS3 is plugged in;
  close it. TextEdit turns ' into curly quotes; a plain-text editor keeps them as typed.
- **Over serial** (115200), `write` writes a scene, `shot` sends the screen to
  `tools/screenshot.py`, and `tap X Y` touches the screen there.

## Train it yourself

1. Clone [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
   [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) with the training options this
   needs (another data folder, starting each training window at a piece, and
   quantisation-aware training), check out commit `4074dae`, the one this model was trained
   with, and set up its environment. The same changes are in `training/esp32-ai.patch`, for
   applying to slvDev's commit `52ebcbb` yourself.

   ```bash
   git clone https://github.com/justinmclean/esp32-ai.git ~/esp32-ai
   git -C ~/esp32-ai checkout 4074dae
   ```

2. Download the Complete Works (5.9 MB, from the GITenberg copy on GitHub) and convert the
   plays:

   ```bash
   training/get_data.sh
   ```

3. Point `ESP32AI` at your esp32-ai checkout, build the training data and tokeniser, then
   train and export into `firmware/model` (about 4 minutes on an M3 MacBook):

   ```bash
   export ESP32AI=~/esp32-ai
   ```

   ```bash
   $ESP32AI/.venv/bin/python training/prepare_shakespeare.py data/complete.txt $ESP32AI/data/bard2
   ```

   ```bash
   training/train.sh
   ```

A new tokeniser means new token ids, so reflash both the model and the app afterwards
(`train.sh` rewrites `firmware/src/vocab.h`).

## Licences and credits

- **Code and model:** MIT (`LICENSE`). `firmware/src/llm.h`, `llm_s3.h` and
  `llm_s3_dot.S` are from [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai),
  a fork of [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), MIT
  (`LICENSE-esp32-ai`), with vector kernels from
  [msb-msb/esp32-ai](https://github.com/msb-msb/esp32-ai) (MIT), and
  `training/esp32-ai.patch` changes that project's training script.
- **Training text:** Shakespeare's plays are public domain. The text is
  [Project Gutenberg](https://www.gutenberg.org/ebooks/100)'s Complete Works, from the
  [GITenberg](https://github.com/GITenberg/The-Complete-Works-of-William-Shakespeare_100)
  copy; it isn't included here.
