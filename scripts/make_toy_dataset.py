"""Generate a tiny synthetic dataset in Market-1501 format (data/toy) so you can test the
whole pipeline + website in minutes before downloading real benchmarks.
NOT for reporting results."""
import os
import random

from PIL import Image, ImageDraw, ImageFilter

ROOT = "data/toy"
random.seed(0)


def person(c, cam):
    w, h = 64, 128
    bg = tuple(random.randint(90, 200) for _ in range(3))
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    jitter = random.randint(-4, 4)
    cx = 32 + jitter
    d.ellipse([cx - 9, 6, cx + 9, 26], fill=c["skin"])
    d.rectangle([cx - 10, 4, cx + 10, 12], fill=c["hair"])
    d.rectangle([cx - 14, 28, cx + 14, 70], fill=c["top"])
    d.rectangle([cx - 13, 70, cx - 2, 118], fill=c["pants"])
    d.rectangle([cx + 2, 70, cx + 13, 118], fill=c["pants"])
    if c["bag"]:
        d.rectangle([cx + 12, 36, cx + 20, 60], fill=c["bag"])
    shade = 0.75 + 0.1 * cam
    im = Image.eval(im, lambda v: int(min(255, v * shade)))
    return im.filter(ImageFilter.GaussianBlur(random.uniform(0, 1.0)))


def rc():
    return tuple(random.randint(0, 255) for _ in range(3))


def main():
    for sub in ("bounding_box_train", "query", "bounding_box_test"):
        os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
    for pid in range(1, 81):
        c = {"skin": (230, 190, 160), "hair": rc(), "top": rc(), "pants": rc(),
             "bag": rc() if random.random() < 0.5 else None}
        train = pid <= 40
        for k in range(6):
            cam = random.randint(1, 3)
            name = f"{pid:04d}_c{cam}s1_{k:06d}_00.jpg"
            if train:
                sub = "bounding_box_train"
            else:
                sub = "query" if k == 0 else "bounding_box_test"
                if k == 0:
                    cam = 1
                    name = f"{pid:04d}_c1s1_{k:06d}_00.jpg"
                elif k == 1:   # guarantee a cross-camera match
                    name = f"{pid:04d}_c2s1_{k:06d}_00.jpg"
                    cam = 2
            person(c, cam).save(os.path.join(ROOT, sub, name))
    print(f"toy dataset written to {ROOT}")


if __name__ == "__main__":
    main()
