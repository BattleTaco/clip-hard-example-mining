"""Download Stanford Cars from a pinned Hugging Face copy and lay it out as one folder per class.

    python scripts/prepare_stanford_cars.py              # download (about 2 GB) and extract
    python scripts/prepare_stanford_cars.py --no-download  # extract files already in data/StanfordCars_raw

The original Stanford host is gone. This uses tanganke/stanford_cars (no login, not gated) at a
fixed commit and checks each file's sha256. Only the clean train and test files are used; the
original train/test split is ignored because the pipeline makes its own splits.

Folders are named year first ('2012_audi_s4_sedan'), so folder_to_label keeps the year and the
196 official classes stay distinct (Stanford Cars treats model years as different classes).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import urllib.request
from pathlib import Path

REPO = "tanganke/stanford_cars"
REVISION = "9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40"
FILES = {
    "train-00000-of-00002.parquet": "b35f21fdeda40973f3b3e1d17bd7a0d2baf8ef249777fc0a0ea7c33c63fa718e",
    "train-00001-of-00002.parquet": "b8fc512aac709672c09f17a1b5ee7ae47585894ca52be753cd4e3af726fdef77",
    "test-00000-of-00002.parquet": "ddb15e6a44573203cc1be170be2f05d1e34b22532d37579a6d53cfd05c21485a",
    "test-00001-of-00002.parquet": "22c54046e4beaeb01d4a6daa72a39c5af50feda6850dbf2b0f784cabf865ccaa",
}


def folder_name(class_name: str) -> str:
    m = re.match(r"^(.*\S)\s+((?:19|20)\d{2})$", class_name.strip())
    if not m:
        raise ValueError(f"no trailing year in {class_name!r}")
    slug = re.sub(r"[^0-9a-z]+", "_", m.group(1).lower()).strip("_")
    return f"{m.group(2)}_{slug}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    import json

    import pyarrow.parquet as pq
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/StanfordCars_raw")
    ap.add_argument("--out", default="data/StanfordCars")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args(argv)
    raw, out = Path(args.raw), Path(args.out)
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        p = raw / name
        if not p.exists():
            if args.no_download:
                raise FileNotFoundError(p)
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{name}"
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, p)
        if sha256(p) != digest:
            raise ValueError(f"{p} does not match its pinned sha256")

    names = None
    n = 0
    for name in FILES:
        pf = pq.ParquetFile(raw / name)
        if names is None:
            meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
            names = meta["info"]["features"]["label"]["names"]
            folders = [folder_name(c) for c in names]
            if len(set(folders)) != len(folders):
                raise ValueError("two classes map to one folder")
        part = name.split("-")[0] + name.split("-")[1]   # train00000 / test00001
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            for img, label in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                d = out / folders[label]
                d.mkdir(parents=True, exist_ok=True)
                dst = d / f"{part}_{n:05d}.jpg"
                if not dst.exists():
                    im = Image.open(io.BytesIO(img["bytes"]))
                    if im.format == "JPEG" and im.mode == "RGB":
                        dst.write_bytes(img["bytes"])
                    else:
                        im.convert("RGB").save(dst, quality=95)
                n += 1
    print(f"{n} images in {len(set(folders))} class folders under {out}")


if __name__ == "__main__":
    main()
