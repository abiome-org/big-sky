"""Run the native renderer per tile and atmosphere. Remap per-view COCO IDs."""

import itertools
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ..analysis.tiles import compile_tiles
from ..project import find_binary, load_json


def _collect(render, labels, out, stem, view, image_id):
    local = load_json(labels / "annotations_coco.json")
    manifest = load_json(labels / "manifest.json")
    (image,) = local["images"]
    rgb = render / f"{view}_rgb.png"
    if (labels / image["file_name"]).resolve() != rgb:
        raise ValueError(f"Unexpected image for {view}: {image['file_name']}")
    files = {
        "image": f"images/{stem}.png",
        "annotations_yolo": f"yolo/{stem}.txt",
        "annotations_coco": "coco_annotations.json",
    }
    shutil.move(rgb, out / files["image"])
    shutil.move(labels / "annotations_yolo.txt", out / files["annotations_yolo"])
    for name in ("semantic_mask", "instance_mask", "semantic_vis", "instance_vis", "depth", "normal"):
        section = "masks" if name.endswith(("_mask", "_vis")) else "images"
        files[name] = f"{section}/{stem}_{name}.png"
        shutil.move(labels / (name + ".png"), out / files[name])
    if view == "orbital":
        for band in ("cir", "ndvi"):
            files[band] = f"images/{stem}_{band}.png"
            shutil.move(render / f"orbital_{band}.png", out / files[band])
    local["images"][0]["file_name"] = files["image"]
    return dict(manifest, **files, image_id=image_id, view=view), local


class CocoWriter:
    """Stream RLE annotations so dataset memory scales with one rendered view."""

    def __init__(self, stream):
        self.stream = stream
        self.images = []
        self.categories = {}
        self.count = 0
        stream.write('{"annotations":[')

    def add(self, local, image_id):
        (image,) = local["images"]
        self.images.append(dict(image, id=image_id))
        for category in local["categories"]:
            if self.categories.setdefault(category["id"], category) != category:
                raise ValueError("Inconsistent category IDs across native views")
        for ann in local["annotations"]:
            if ann["image_id"] != image["id"] or ann["category_id"] not in self.categories:
                raise ValueError("Invalid native COCO annotation")
            if self.count:
                self.stream.write(",")
            self.count += 1
            self.stream.write(json.dumps(dict(ann, id=self.count, image_id=image_id), allow_nan=False))

    def finish(self):
        self.stream.write('],"images":')
        json.dump(self.images, self.stream, allow_nan=False)
        self.stream.write(',"categories":')
        json.dump(list(self.categories.values()), self.stream, allow_nan=False)
        self.stream.write("}\n")


def export(project, directory, views, presets, gsd, spp, lens_profile=None, atcor=None, color_profile=None, gpu_denoise=False):
    if not views or not set(views) <= {"orbital", "oblique", "street"}:
        raise ValueError("Views must be orbital, oblique or street")
    if lens_profile is not None and set(views) == {"orbital"}:
        raise ValueError("A perspective lens needs an oblique or street view")
    if not presets or any(not p.isalnum() for p in presets):
        raise ValueError("Invalid atmosphere preset")
    if not 0 < gsd < math.inf or spp < 1:
        raise ValueError("Expected positive GSD and samples per pixel")
    out = Path(directory).expanduser().resolve()
    binary = find_binary()
    paths = compile_tiles(project)
    profile = load_json(project.observations / "site_profile.json")
    env = os.environ.copy()
    if profile["knowledge_dir"]:
        env["SIERRA_KNOWLEDGE_DIR"] = profile["knowledge_dir"]
    for folder in ("images", "yolo", "masks"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    tmp_coco = out / "coco_annotations.json.tmp"
    with tmp_coco.open("w", encoding="utf8") as annotations:
        coco = CocoWriter(annotations)
        for index, (tile, preset) in enumerate(itertools.product(paths, presets)):
            with TemporaryDirectory(dir=out) as tmp:
                command = [
                    str(binary),
                    "--tile",
                    str(tile),
                    "--out",
                    tmp,
                    "--dataset",
                    "--views",
                    ",".join(views),
                    "--atmo-preset",
                    preset,
                    "--gsd",
                    str(gsd),
                    "--spp",
                    str(spp),
                ]
                if atcor is not None:
                    spec = str(atcor)
                    command.extend(["--atcor", spec])
                    if ".." in spec or "," in spec:
                        base_seed = int(load_json(tile).get("seed", 42))
                        command.extend(["--seed", str(base_seed + index)])
                if color_profile is not None:
                    command.extend(["--color-profile", color_profile])
                if lens_profile is not None:
                    command.extend(["--lens-profile", str(lens_profile.resolve(strict=True))])
                if gpu_denoise:
                    command.append("--gpu-denoise")
                subprocess.run(command, check=True, env=env, cwd=project.root)
                for j, view in enumerate(views):
                    stem = f"{tile.stem}_{view}_{preset}"
                    labels = Path(tmp) / view if j else Path(tmp)
                    image_id = len(coco.images) + 1
                    _, local = _collect(Path(tmp), labels, out, stem, view, image_id)
                    coco.add(local, image_id)
        coco.finish()
    tmp_coco.replace(out / "coco_annotations.json")
    return out
