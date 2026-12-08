import os
import re
import sys
from pathlib import Path
from urllib.parse import quote

readme = Path(sys.argv[1])
root = readme.resolve().parent
repo, ref = os.environ["REPO"], os.environ["REF"]
raw = f"https://raw.githubusercontent.com/{repo}/{ref}"
blob = f"https://github.com/{repo}/blob/{ref}"
image_suffixes = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
text = readme.read_bytes().decode("utf-8")
parts = []
position = 0

for match in re.finditer(r'\b(?:src|href)="([^"\r\n]+)"|\]\(([^<>\s)]+)\)', text):
    target = match[match.lastindex]
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|[#/]", target):
        continue
    path = re.split(r"[?#]", target, maxsplit=1)[0]
    assert (root / path).exists(), f"README links to {target!r}, which does not exist under {root}"
    base = raw if path.lower().endswith(image_suffixes) else blob
    url = f"{base}/{quote(path)}{target[len(path) :]}"
    start, end = match.span(match.lastindex)
    parts.extend((text[position:start], url))
    position = end
    print(f"{target} -> {url}")

parts.append(text[position:])
readme.write_bytes("".join(parts).encode("utf-8"))
