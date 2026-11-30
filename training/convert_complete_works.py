#!/usr/bin/env python3
"""Turn Project Gutenberg's Complete Works of Shakespeare (ebook 100) into speeches, in the
same layout as tiny Shakespeare: a name and a colon on one line, the lines spoken, a blank
line.

    python3 training/convert_complete_works.py data/gutenberg/pg100.txt data/complete.txt

The Gutenberg text has two layouts. In some plays a speech is a speaker's name in capitals
ending in a full stop ("BARNARDO.") on its own line, then the lines, then a blank line. In
most, the name starts the first line ("  DUNCAN. Great happiness!"), the rest of the speech
is indented, and the next speech or a stage direction follows straight on. Kept: every such speech, with stage
directions taken out (indented or far-right lines such as "Exeunt.", "Enter ..." lines, and
bracketed ones such as "[_Exit._]" or "[_Aside._]"). Left out: everything that isn't a speech (title pages,
contents, cast lists, act and scene headings, the sonnets and poems) and Project Gutenberg's
licence text before and after the book. Curly quotes, dashes and accented letters become
plain ones, as the CoreS3 types plain characters.
"""
import re
import sys
import unicodedata

NAME = re.compile(r"^[A-Z][A-Z0-9 ,'&-]*[A-Z]\.$")      # "BARNARDO.", "FIRST CITIZEN."
INLINE = re.compile(r"^ {2}([A-Z][A-Z0-9 ,'&-]*[A-Z])\. +(.*)$")   # "  DUNCAN. Great happiness!"
STAGE = re.compile(r"^(Re-?enter|Enter|Exeunt|Exit)\b\.?")
GAP = re.compile(r" {3,}")                                 # a gap before a direction
DIRECTION = re.compile(r"\[_.*?_\]|\[.*?\]")              # "[_Exit._]", "[_Aside._]"
PLAIN = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "--",
         "–": "-", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE"}


def plain(s):
    for a, b in PLAIN.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.replace("_", "")                             # italics markers


def main():
    text = open(sys.argv[1], encoding="utf-8-sig").read().replace("\r\n", "\n")
    start = text.index("*** START OF")
    start = text.index("\n", start)
    end = text.index("*** END OF")
    speeches, names = [], set()
    name, kept = None, []

    def finish():
        if name and kept:
            speeches.append(name + ":\n" + "\n".join(kept) + "\n")
            names.add(name)

    bracket = False                                       # inside a direction that runs on

    def keep(line):
        nonlocal bracket
        line = line.replace("\t", "   ")
        if bracket:                                       # "aside] The matter?"
            if "]" not in line:
                return
            line, bracket = line.split("]", 1)[1], False
        line = GAP.split(line.strip())[0]                  # a direction off to the right
        line = DIRECTION.sub("", line)
        if "[" in line:                                   # "I think th'art mad. [Rises and walks"
            line, bracket = line.split("[", 1)[0], True
        line = plain(line).strip()
        if STAGE.match(line) and (len(line.split()) == 1 or re.search(r"\b[A-Z]{2,}\b", line)):
            return                                        # "Enter MESSENGER and TALBOT.", "Exeunt"
        if line:
            kept.append(line)

    for line in text[start:end].split("\n"):
        a, b = NAME.match(line), INLINE.match(line)
        if a and len(line) <= 40:                         # layout A: "BARNARDO." alone
            finish()
            name, kept, layout = plain(line[:-1]), [], "A"
        elif b:                                           # layout B: "  DUNCAN. Great happiness!"
            finish()
            name, kept, layout = plain(b.group(1)), [], "B"
            keep(b.group(2))
        elif name is None:
            continue
        elif not line.strip():
            if layout == "A":                             # A: a blank line ends the speech
                finish()
                name = None
        elif layout == "A":
            if not line.startswith(" "):                  # indented lines are directions
                keep(line)
        elif re.match(r"^ {4}\S", line):                     # B: speech lines are indented 4
            keep(line)
        elif not line.startswith(" "):                    # B: "Enter ...", "SCENE ...": the end
            finish()
            name = None
    finish()
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(speeches))
    size = sum(len(s) + 1 for s in speeches)
    print(f"{len(speeches):,} speeches by {len(names):,} speakers, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
