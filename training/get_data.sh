#!/bin/bash
# Download Project Gutenberg's Complete Works of William Shakespeare (ebook 100, public
# domain, about 5.9 MB) from the GITenberg copy on GitHub, and turn the plays into speeches
# in data/complete.txt.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/gutenberg
curl -sfL -o data/gutenberg/pg100.txt https://raw.githubusercontent.com/GITenberg/The-Complete-Works-of-William-Shakespeare_100/master/100-0.txt
python3 training/convert_complete_works.py data/gutenberg/pg100.txt data/complete.txt
