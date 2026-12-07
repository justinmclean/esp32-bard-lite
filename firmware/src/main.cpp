// Bard Lite on the M5Stack CoreS3 / CoreS3 SE: a small model, trained from scratch on
// Shakespeare's plays, writes a scene, and the CoreS3 types it into your computer as a USB
// keyboard.
// Open any text editor, tap Write a scene, click into the editor during the countdown, and
// the lines appear as the model writes them. Nothing is installed on the computer: it just
// sees a keyboard.
//
// Typing starts off, so it only writes on its own screen until you turn typing on.
// Serial (115200): "write" writes a scene; "shot" saves the screen (tools/screenshot.py);
// "tap X Y" touches the screen there.
#include <M5Unified.h>
#include "USB.h"
#include "USBHIDKeyboard.h"
#include "esp_partition.h"
#include "model_dir.h"
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "vocab.h"

#ifndef MODEL_OFFSET
#define MODEL_OFFSET 0x410000               // within the "model" partition (packed layout)
#endif
static const float TEMPERATURE = 0.8f;
static const int TOP_K = 40;
// Weights moved from PSRAM to internal RAM, which is faster: about 1 ms a token per 32 KB.
// 176 KB leaves the app about 40 KB of internal RAM.
static const size_t SRAM_WEIGHTS = 176 * 1024;

static USBHIDKeyboard keyboard;
static Model model;
static Scratch s;

// ---- the model -------------------------------------------------------------------------------
static void fatal(const char *msg) {
  M5.Display.fillScreen(TFT_MAROON);
  M5.Display.setTextColor(TFT_WHITE);
  M5.Display.setCursor(8, 8);
  M5.Display.setFont(&fonts::Font2);
  M5.Display.print(msg);
  for (;;) { Serial.printf("FATAL: %s\n", msg); delay(2000); }
}

static void *ps(size_t n) { void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM); if (!p) fatal("out of PSRAM"); return p; }
static void *sram(size_t n) { void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); if (!p) fatal("out of RAM"); return p; }

static void loadModel() {
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) fatal("no model partition");
  const void *base;
  esp_partition_mmap_handle_t h;
  size_t off = model_dir_find(part, "bard-lite", MODEL_OFFSET);   // the lookup table, else MODEL_OFFSET
  if (esp_partition_mmap(part, off, part->size - off, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK)
    fatal("could not map the model");
  if (llm_load((const uint8_t *)base, &model)) fatal("no model at 0x5A0000: pio run -t upload_model");
  if (model.out_vocab != VOCAB_N) fatal("model and vocab.h don't match");
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x = (float *)sram(D * 4);
  s.h = (float *)sram((F > D ? F : D) * 4);
  s.qkv = (float *)sram(3 * D * 4);
  s.att = (float *)sram(D * 4);
  s.g1 = (float *)sram(F * 4);
  s.g2 = (float *)sram((P > F ? P : F) * 4);
  s.ple = (float *)sram(L * P * 4);
  s.tmpP = (float *)sram(L * P * 4);
  s.trow = (float *)sram(L * P * 4);
  s.scores = (float *)sram(S * 4);
  s.logits = (float *)ps((size_t)model.out_vocab * 4);
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  llm_kv_quant_bind(&model, &s, ps(llm_kv_main_bytes(&model)), ps(llm_kv_key_bytes(&model)),
                    sram(llm_kv_hot_bytes(&model)));
  // The S3's vector instructions, both cores, and SRAM_WEIGHTS of weights in internal RAM.
  // If this fails, the portable code still runs, more slowly.
  int n = llm_s3_init(&model, NULL, 1, SRAM_WEIGHTS);
  Serial.printf("llm_s3_init: %d (%u KB in internal RAM, %u KB internal RAM free)\n", n,
                (unsigned)(llm_s3_sram_used / 1024),
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
}

// The next token: temperature 0.8 over the 40 likeliest.
static int sample() {
  return llm_sample_top_k(s.logits, model.out_vocab, TOP_K, TEMPERATURE, esp_random() / 4294967296.0f);
}

// ---- screen ------------------------------------------------------------------------------
static int W, H;
static const int TOP_H = 28, TEXT_Y = 30, BTN_Y = 272, BTN_H = 42;
static M5Canvas lineBuf(&M5.Display);       // one row of text, pushed to the display on its own
static bool typing = false;                 // type into the computer too: off until you turn it on
static String text;                         // the scene so far

static void drawTop(const char *right) {
  M5.Display.fillRect(0, 0, W, TOP_H, TFT_NAVY);
  M5.Display.setTextColor(TFT_WHITE, TFT_NAVY);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  M5.Display.setTextDatum(middle_left);
  M5.Display.drawString("Bard Lite", 8, TOP_H / 2);
  M5.Display.setFont(&fonts::Font2);
  M5.Display.setTextDatum(middle_right);
  M5.Display.drawString(right, W - 8, TOP_H / 2);
}

static void drawButtons(bool busy) {
  M5.Display.fillRoundRect(6, BTN_Y, W / 2 - 9, BTN_H, 8, busy ? TFT_DARKGREY : TFT_DARKCYAN);
  M5.Display.fillRoundRect(W / 2 + 3, BTN_Y, W / 2 - 9, BTN_H, 8, typing ? TFT_DARKGREEN : TFT_DARKGREY);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextColor(TFT_WHITE);
  M5.Display.drawString(busy ? "Writing..." : "Write a scene", W / 4, BTN_Y + BTN_H / 2);
  M5.Display.drawString(typing ? "Typing: on" : "Typing: off", 3 * W / 4, BTN_Y + BTN_H / 2);
}

// The scene, word-wrapped. While it is being written the end shows and older lines scroll
// off the top; once it is done, drag up or down in the text to read the rest.
// Lines a newline or a wrap has finished never change, so each token re-wraps only the
// unfinished last line, and only the rows that changed are sent to the display: usually one
// row of 16 pixels instead of the whole text area.
static const int LINE_H = 16, KEEP = 16;
static int ROWS;
static std::vector<String> done;            // the finished lines
static std::vector<bool> doneName;          // a speaker's name: colour it
static int nDone;                           // finished lines so far
static String cur;                          // the unfinished last line
static bool curName;
static int scrollTop = -1;                  // first line shown, or -1 to follow the end
static int lineStart;                       // where in text the unfinished line starts
static bool lineWrapped, startOfSpeech;     // it began with a wrap; it starts a speech
static String shown[KEEP];                  // what each row on the screen has now
static bool shownName[KEEP];

static void finish(const String &l, bool name) {
  done.push_back(l); doneName.push_back(name);
  nDone++;
}

static void setText(const String &t) {
  text = t;
  done.clear(); doneName.clear(); cur = ""; curName = false; scrollTop = -1;
  nDone = 0; lineStart = 0; lineWrapped = false; startOfSpeech = true;
}

// A name is a whole line of its own, ending in a colon, that starts a speech: the first
// line, or one after a blank line. A wrapped piece of verse that happens to end in a colon
// isn't one.
static void drawRows();

static void drawText() {
  const int maxW = W - 12;
  cur = "";
  bool wrapped = lineWrapped, sos = startOfSpeech;
  int i = lineStart;
  while (i < (int)text.length()) {
    if (text[i] == '\n') {
      finish(cur, sos && !wrapped && cur.endsWith(":"));
      sos = cur.length() == 0;              // a blank line: the next line starts a speech
      cur = "";
      wrapped = false;
      i++;
      lineStart = i; lineWrapped = false; startOfSpeech = sos;
      continue;
    }
    int j = i;
    while (j < (int)text.length() && text[j] != ' ' && text[j] != '\n') j++;
    String word = text.substring(i, j);
    String trial = cur.length() ? cur + " " + word : word;
    if (lineBuf.textWidth(trial) > maxW && cur.length()) {
      finish(cur, false);
      cur = word;
      wrapped = true;
      sos = false;
      lineStart = i; lineWrapped = true; startOfSpeech = false;
    } else cur = trial;
    i = j;
    if (i < (int)text.length() && text[i] == ' ') i++;
  }
  curName = sos && !wrapped && cur.endsWith(":");
  drawRows();
}

static int maxTop() { return max(0, nDone + 1 - ROWS); }

// The rows on screen, from scrollTop (or the end); only rows that changed are redrawn.
static void drawRows() {
  int first = scrollTop < 0 ? maxTop() : min(scrollTop, maxTop());
  static const String blank;
  for (int r = 0; r < ROWS; r++) {
    int k = first + r;
    const String &l = k < nDone ? done[k] : k == nDone ? cur : blank;
    bool name = k < nDone ? (bool)doneName[k] : k == nDone && curName;
    if (l == shown[r] && name == shownName[r]) continue;
    lineBuf.fillSprite(TFT_BLACK);
    lineBuf.setTextColor(name ? TFT_YELLOW : TFT_WHITE);
    lineBuf.drawString(l, 6, 0);
    lineBuf.pushSprite(0, TEXT_Y + r * LINE_H);
    shown[r] = l; shownName[r] = name;
  }
  // A thin bar on the right shows where you are when the scene is longer than the screen.
  int n = nDone + 1;
  M5.Display.fillRect(W - 3, TEXT_Y, 3, ROWS * LINE_H, TFT_BLACK);
  if (n > ROWS) {
    int h = max(8, ROWS * LINE_H * ROWS / n), y = (ROWS * LINE_H - h) * first / maxTop();
    M5.Display.fillRect(W - 3, TEXT_Y + y, 3, h, TFT_DARKGREY);
  }
}

static void scrollTo(int top) {
  top = constrain(top, 0, maxTop());
  scrollTop = top == maxTop() ? -1 : top;
  drawRows();
}

static void screenshot() {
  static uint16_t row[320];
  Serial.printf("SHOT %d %d\n", W, H);
  for (int y = 0; y < H; y++) {
    M5.Display.readRect(0, y, W, 1, row);
    Serial.write((const uint8_t *)row, W * 2);
  }
  Serial.flush();
}

// ---- typing ------------------------------------------------------------------------------
// One token's text onto the computer, a character at a time, as a US keyboard would type it.
static void typeOut(const uint8_t *b, int len) {
  for (int i = 0; i < len; i++) {
    if (b[i] == '\n') keyboard.write(KEY_RETURN);
    else if (b[i] >= 32 && b[i] < 127) keyboard.write(b[i]);
  }
}

// ---- writing a scene -----------------------------------------------------------------------
static void writeScene() {
  drawButtons(true);
  setText("");
  if (typing)                               // time to click into a text editor
    for (int i = 3; i >= 1; i--) {
      char s[40];
      snprintf(s, sizeof s, "Click into a text editor: %d", i);
      setText(s);
      drawText();
      delay(1000);
    }
  setText("");
  drawTop("writing...");
  int pos = 0, tok = EOT_ID;
  int64_t t0 = esp_timer_get_time();
  llm_forward(&model, tok, pos++, &s);      // start from the end token: a new scene
  int steps = 0;
  while (pos < model.c.seq_len) {
    tok = sample();
    if (tok == EOT_ID) break;
    const uint8_t *b = VOCAB_BLOB + VOCAB_OFF[tok];
    int len = VOCAB_OFF[tok + 1] - VOCAB_OFF[tok];
    text += String((const char *)b).substring(0, len);
    if (typing) typeOut(b, len);
    drawText();
    llm_forward(&model, tok, pos++, &s);
    steps++;
  }
  if (typing) keyboard.write(KEY_RETURN);
  float secs = (esp_timer_get_time() - t0) / 1e6f;
  char r[32];
  snprintf(r, sizeof r, "%.1f tokens/s", steps / secs);
  drawTop(r);
  Serial.printf("\n%s\n--- %d tokens in %.1f s ---\n", text.c_str(), steps, secs);
  drawButtons(false);
}

// ---- main ----------------------------------------------------------------------------------
static int fakeX = -1, fakeY = -1;

void setup() {
  M5.begin();
  keyboard.begin();
  USB.begin();                              // a keyboard and a serial port, both over USB
  Serial.begin(115200);
  M5.Display.setRotation(1);                // portrait on the CoreS3, as the other demos
  W = M5.Display.width();
  H = M5.Display.height();
  M5.Display.fillScreen(TFT_BLACK);
  ROWS = (BTN_Y - TEXT_Y - 4) / LINE_H;
  drawTop("loading...");
  loadModel();
  lineBuf.setPsram(false);                  // internal RAM: 7.5 KB, after the model has its share
  if (!lineBuf.createSprite(W, LINE_H)) { lineBuf.setPsram(true); lineBuf.createSprite(W, LINE_H); }
  lineBuf.setFont(&fonts::Font2);
  lineBuf.setTextDatum(top_left);
  drawTop("trained on Shakespeare");
  setText("Tap Write a scene. To have it typed into your computer too, open a text editor, "
         "then turn typing on.");
  drawText();
  drawButtons(false);
}

void loop() {
  static char line[24];
  static int dragAcc = 0;
  static int len;
  bool write = false;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line[len] = 0;
      if (!strcmp(line, "shot")) screenshot();
      if (!strcmp(line, "write")) write = true;
      if (!strncmp(line, "tap ", 4)) sscanf(line + 4, "%d %d", &fakeX, &fakeY);
      if (!strncmp(line, "scroll ", 7)) scrollTo(atoi(line + 7));
      len = 0;
    } else if (len < 23) line[len++] = c;
  }
  M5.update();
  auto t = M5.Touch.getDetail();
  int x = fakeX >= 0 ? fakeX : t.x, y = fakeX >= 0 ? fakeY : t.y;
  bool clicked = fakeX >= 0 || t.wasClicked();
  fakeX = -1;
  // Swipe in the text to scroll: a finger moving down shows earlier lines. The position is
  // tracked here while the finger is down, as M5Unified calls a quick swipe a flick, not a drag.
  static int lastY = -1;
  if (t.isPressed() && t.base_y >= TEXT_Y && t.base_y < BTN_Y) {
    if (lastY >= 0) dragAcc += t.y - lastY;
    lastY = t.y;
    int lines = dragAcc / LINE_H;
    if (lines) {
      dragAcc -= lines * LINE_H;
      scrollTo((scrollTop < 0 ? maxTop() : scrollTop) - lines);
    }
  } else { dragAcc = 0; lastY = -1; }
  if (clicked && y >= BTN_Y) {
    if (x < W / 2) write = true;
    else { typing = !typing; drawButtons(false); }
  }
  if (write) writeScene();
  delay(5);
}
