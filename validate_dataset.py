"""Inspect the expected boat-detection dataset ZIP without extracting it."""
import argparse
from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile
import xml.etree.ElementTree as ET


def validate(path):
    with ZipFile(path) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"CRC check failed for {corrupt}")
        names = [i.filename for i in archive.infolist() if not i.is_dir()]
        names_set = set(names)
        if len(names) != len(names_set):
            raise ValueError("Duplicate ZIP member names.")
        annotations = sorted(n for n in names if PurePosixPath(n).parent.name == "annotations" and n.endswith(".xml"))
        images = {n for n in names if PurePosixPath(n).parent.name == "images" and n.endswith(".png")}
        labels = Counter()
        linked_images = set()
        if not annotations:
            raise ValueError("No XML annotations found.")
        for name in annotations:
            root = ET.fromstring(archive.read(name))
            filename = root.findtext("filename")
            if not filename or PurePosixPath(filename).name != filename:
                raise ValueError(f"Invalid image filename in {name}")
            image = str(PurePosixPath(name).parent.parent / "images" / filename)
            if image not in images:
                raise ValueError(f"Missing image: {image}")
            if image in linked_images:
                raise ValueError(f"Duplicate image reference: {image}")
            linked_images.add(image)
            for obj in root.findall("object"):
                label = obj.findtext("name")
                if not label:
                    raise ValueError(f"Missing label in {name}")
                x0, y0, x1, y1 = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                if x1 <= x0 or y1 <= y0:
                    raise ValueError(f"Degenerate bounding box in {name}")
                labels[label] += 1
        if images != linked_images:
            raise ValueError("Some PNG images have no matching annotation.")
        print(f"Images: {len(images)}")
        print(f"Annotations: {len(annotations)}")
        print(f"Boxes: {sum(labels.values())}")
        print(f"Labels: {dict(labels)}")
        print("ZIP integrity and image/annotation pairing checks passed.")
        if (len(images), len(annotations), sum(labels.values()), set(labels)) != (621, 621, 1951, {"boat"}):
            print("WARNING: counts or labels differ from the supplied Dataset 1.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path")
    args = parser.parse_args()
    validate(args.zip_path)
