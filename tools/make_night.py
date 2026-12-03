"""Make a "night" copy of the val and test splits: same scenes, same labels, darker and noisier.

    python tools/make_night.py --data data/coco128/data.yaml
    python tools/make_night.py --data data/coco128/data.yaml --strength 1.5 --preview

It is a PROXY for night, not real night: exposure drop, gamma, sensor noise (shot + read), a colour cast from
street lamps, mild blur and JPEG re-compression, sometimes a glare spot. Real night also changes what is in
the scene (headlights, reflections, people in dark clothes). If you have real night photos, use them instead.

Output, next to the day data:
  data/<name>/night/images/{val,test}, data/<name>/night/labels/{val,test}
  data/<name>/data_night.yaml   (train = day train, val/test = night)
  data/<name>/night/preview.jpg (day vs night, with --preview)
Works for any image dataset: YOLO layout (images/ + labels/, labels copied unchanged) or a classification layout
(split/class/img.jpg, the class folders are kept). For classification write a tiny data.yaml yourself:
  path: /abs/path/to/mydata
  train: train
  val: val
  test: test
Every image is transformed with its own seed (hash of file name + --seed), so reruns give the same pixels.

Data mixture (a training technique, optional):
  python tools/make_night.py --data data/<name>/data.yaml --train-mix 0.5
adds night copies of 50% of the TRAIN images (different seed) and writes data/<name>/data_mix.yaml
(train = day + night copies, val = day val, so checkpoint selection stays comparable with the baseline).
Caveat to write in your report: if you train on this generator and measure on this generator, part of the
gain is "learning the generator". Check on real night photos if you can.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from common import images_in, label_for, load_yaml, save_yaml, split_dir


def nightify(img: Image.Image, rng: np.random.Generator, strength: float = 1.0) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    s = strength
    gain = rng.uniform(0.22, 0.38) ** s            # exposure drop
    gamma = 1.0 + rng.uniform(0.4, 0.8) * s        # crush the shadows
    x = np.clip(x, 0, 1) ** gamma * gain
    cast = rng.choice([np.array([1.10, 0.95, 0.70]),   # sodium lamp (orange)
                       np.array([0.85, 0.95, 1.15]),   # LED / moonlight (blue)
                       np.array([1.0, 1.0, 1.0])])
    x = x * cast
    if rng.random() < 0.35:                         # glare spot from a lamp or headlight
        h, w = x.shape[:2]
        cy, cx = rng.uniform(0.05, 0.6) * h, rng.uniform(0.05, 0.95) * w
        r = rng.uniform(0.04, 0.12) * max(h, w)
        yy, xx = np.ogrid[:h, :w]
        x = x + (np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * rng.uniform(0.5, 1.0))[..., None]
    shot = np.sqrt(np.clip(x, 0, 1)) * rng.uniform(0.04, 0.08) * s
    read = rng.uniform(0.015, 0.03) * s
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * (shot + read)
    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.4) * s))
    return out


def seed_for(name: str, seed: int) -> int:
    return int(hashlib.sha1(f"{name}:{seed}".encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="day data.yaml from prepare_data.py")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--strength", type=float, default=1.0, help="0.5 = dusk, 1 = night, 1.5 = very dark")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--train-mix", type=float, default=0.0, help="fraction of train images to add as night copies")
    a = ap.parse_args()

    data = Path(a.data).resolve()
    root = data.parent
    night = root / "night"
    if night.exists():
        shutil.rmtree(night)
    made = {}
    pairs = []
    for s in a.splits:
        src = split_dir(data, s)
        if not src or not src.exists():
            print(f"skip {s}: not in {data.name}")
            continue
        for p in images_in(src):
            rng = np.random.default_rng(seed_for(p.name, a.seed))
            rel = p.relative_to(src).with_suffix(".jpg")  # keeps class subfolders for classification
            dst = night / "images" / s / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            n = nightify(Image.open(p), rng, a.strength)
            n.save(dst, quality=int(rng.integers(55, 75)))
            lab = label_for(p)
            if lab is not None:
                ldst = night / "labels" / s / rel.with_suffix(".txt")
                ldst.parent.mkdir(parents=True, exist_ok=True)
                ldst.write_text(lab.read_text() if lab.exists() else "")
            made[s] = made.get(s, 0) + 1
            if len(pairs) < 6:
                pairs.append((p, dst))
    d = load_yaml(data)
    cfg = {"path": str(root), "train": d["train"]}
    for s in made:
        cfg[s] = f"night/images/{s}"
    if "names" in d:
        cfg["names"] = d["names"]
    save_yaml(cfg, root / "data_night.yaml")
    print("night images:", made, "->", root / "data_night.yaml")

    if a.train_mix > 0:
        src = split_dir(data, "train")
        ims = images_in(src)
        rs = np.random.default_rng(a.seed + 1000)
        pick = rs.choice(len(ims), size=max(1, int(len(ims) * a.train_mix)), replace=False)
        for i in sorted(pick):
            p = ims[i]
            rng = np.random.default_rng(seed_for(p.name, a.seed + 1000))
            rel = p.relative_to(src)
            rel = rel.with_name(rel.stem + "_n.jpg")
            dst = night / "images" / "train_mix" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            nightify(Image.open(p), rng, a.strength).save(dst, quality=int(rng.integers(55, 75)))
            lab = label_for(p)
            if lab is not None:
                ldst = night / "labels" / "train_mix" / rel.with_suffix(".txt")
                ldst.parent.mkdir(parents=True, exist_ok=True)
                ldst.write_text(lab.read_text() if lab.exists() else "")
        mix = {"path": str(root), "train": [d["train"], "night/images/train_mix"], "val": d["val"]}
        if d.get("test"):
            mix["test"] = d["test"]
        if "names" in d:
            mix["names"] = d["names"]
        save_yaml(mix, root / "data_mix.yaml")
        print(f"train mix: +{len(pick)} night copies -> {root / 'data_mix.yaml'}")

    if a.preview and pairs:
        tiles = []
        for day_p, night_p in pairs:
            dimg = Image.open(day_p).convert("RGB")
            nimg = Image.open(night_p).convert("RGB")
            h = 220
            dimg = dimg.resize((int(dimg.width * h / dimg.height), h))
            nimg = nimg.resize((int(nimg.width * h / nimg.height), h))
            tile = Image.new("RGB", (dimg.width, 2 * h + 6), "white")
            tile.paste(dimg, (0, 0))
            tile.paste(nimg, (0, h + 6))
            tiles.append(tile)
        W = sum(t.width for t in tiles) + 6 * (len(tiles) - 1)
        sheet = Image.new("RGB", (W, tiles[0].height), "white")
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0))
            x += t.width + 6
        sheet.save(night / "preview.jpg", quality=88)
        print("preview:", night / "preview.jpg")


if __name__ == "__main__":
    main()
