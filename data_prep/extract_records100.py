# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Extract only the 100 Hz signal records from the PTB-XL archive.

The archive also carries a 500 Hz copy of every recording, which this project
does not need. Members are checked for path traversal before extraction.
"""

import sys
import zipfile
from pathlib import Path

ARCHIVE = Path(sys.argv[1])
DEST = Path(sys.argv[2])
DEST.mkdir(parents=True, exist_ok=True)
dest_resolved = DEST.resolve()

wanted, skipped, unsafe = [], 0, []

with zipfile.ZipFile(ARCHIVE) as z:
    names = z.namelist()
    print(f"members in archive: {len(names)}")
    roots = sorted({n.split("/")[0] for n in names})
    print(f"top level entries: {roots}")

    for n in names:
        if n.endswith("/"):
            continue
        tail = n.split("/", 1)[1] if "/" in n else n
        if tail.startswith("records500/"):
            skipped += 1
            continue
        target = (DEST / tail).resolve()
        if not str(target).startswith(str(dest_resolved)):
            unsafe.append(n)
            continue
        wanted.append((n, tail))

    print(f"skipping 500 Hz members: {skipped}")
    print(f"refusing unsafe paths: {len(unsafe)}")
    if unsafe:
        for n in unsafe[:5]:
            print(f"  {n}")
    print(f"extracting: {len(wanted)}")

    total = 0
    for i, (n, tail) in enumerate(wanted, 1):
        out = DEST / tail
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(n) as src, open(out, "wb") as fh:
            data = src.read()
            fh.write(data)
            total += len(data)
        if i % 5000 == 0:
            print(f"  {i} / {len(wanted)}  ({total / 1e9:.2f} GB)")

print(f"done. {len(wanted)} files, {total / 1e9:.2f} GB into {DEST}")
