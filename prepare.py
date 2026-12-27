"""Find the images and XML files, then build a YOLO dataset (class D40 only)."""
import random, shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path("dataset")          # put the unzipped Kaggle files here
OUT = Path("data").resolve()

images = {p.stem: p for p in SRC.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
xmls = sorted(p for p in SRC.rglob("*.xml") if p.stem in images)
print("Images:", len(images), "| matched XML files:", len(xmls))
if not xmls:
    raise SystemExit("No image + XML pairs found. Check the dataset folder.")

random.Random(42).shuffle(xmls)
cut = int(0.8 * len(xmls))
total = 0
for split, files in [("train", xmls[:cut]), ("val", xmls[cut:])]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for xml in files:
        root = ET.parse(xml).getroot()
        w, h = float(root.findtext("size/width")), float(root.findtext("size/height"))
        lines = []
        for obj in root.findall("object"):
            if obj.findtext("name") != "D40":
                continue
            x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{k}"))
                              for k in ("xmin", "ymin", "xmax", "ymax"))
            lines.append(f"0 {(x1+x2)/2/w} {(y1+y2)/2/h} {(x2-x1)/w} {(y2-y1)/h}")
        total += len(lines)
        img = images[xml.stem]
        shutil.copy(img, OUT / "images" / split / img.name)
        (OUT / "labels" / split / f"{xml.stem}.txt").write_text("\n".join(lines))

(OUT / "data.yaml").write_text(
    f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames: [pothole]\n")
print("Potholes:", total, "| saved to", OUT)
