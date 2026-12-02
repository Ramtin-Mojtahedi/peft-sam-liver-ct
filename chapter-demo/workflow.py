"""Run the CT contouring example from Segment Anything Model in Medical Imaging."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import SimpleITK as sitk


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_ct(path):
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a scalar 3D CT volume.")
    return image


def read_boxes(path, size):
    width, height, depth = size
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    boxes = {}
    for row in rows:
        z, x0, y0, x1, y1 = [int(row[k]) for k in ("z", "x_min", "y_min", "x_max", "y_max")]
        if z in boxes or not (0 <= z < depth and 0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
            raise ValueError(f"Duplicate slice or invalid coordinates: {row}")
        boxes[z] = [x0, y0, x1, y1]
    if not boxes or sorted(boxes) != list(range(min(boxes), max(boxes) + 1)):
        raise ValueError("Provide one box per slice across the visible extent of this lesion.")
    return dict(sorted(boxes.items()))


def window(plane):
    hu = np.asarray(plane, dtype=np.float32)
    if not np.isfinite(hu).all():
        raise ValueError("CT contains a nonfinite value.")
    return ((np.clip(hu, -160, 240) + 160) * (255 / 400)).astype(np.uint8)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def prepare(a):
    ct = read_ct(a.ct)
    boxes = read_boxes(a.boxes, ct.GetSize())
    volume = sitk.GetArrayViewFromImage(ct)
    a.out.mkdir(parents=True, exist_ok=False)
    entries = []
    for z, box in boxes.items():
        name = f"ct_z{z:04d}.png"
        Image.fromarray(window(volume[z])).save(a.out / name)
        entries.append(dict(z=z, xyxy=box, png=name, sha256=fingerprint(a.out / name)))
    write_json(a.out / "inputs.json", dict(ct_sha256=fingerprint(a.ct), slices=entries))


def load_binary(path, shape):
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.shape != shape or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"Expected a native-size 0/1 mask: {path.name}")
    return mask.astype(np.uint8)


def overlay(gray, mask, box):
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    fg = mask.astype(bool)
    rgb[fg] = (0.45 * rgb[fg] + 0.55 * np.array([255, 210, 20])).astype(np.uint8)
    view = Image.fromarray(rgb)
    ImageDraw.Draw(view).rectangle(tuple(box), outline=(15, 160, 255), width=1)
    return view


def infer(a):
    script = (a.medsam / "MedSAM_Inference.py").resolve(strict=True)
    checkpoint = a.checkpoint.resolve(strict=True)
    manifest = json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(script.parent), "rev-parse", "HEAD"],
                              check=True, text=True, capture_output=True).stdout.strip()
    write_json(a.out / "run.json", dict(medsam_commit=revision,
               checkpoint_sha256=fingerprint(checkpoint), ct_sha256=manifest["ct_sha256"],
               device=a.device, python=platform.python_version()))
    review = []
    for item in manifest["slices"]:
        path = (a.inputs / item["png"]).resolve(strict=True)
        if fingerprint(path) != item["sha256"]:
            raise ValueError(f"Prepared image changed: {path.name}")
        subprocess.run([sys.executable, str(script), "-i", str(path), "-o", str(a.out.resolve()),
                        "--box", json.dumps(item["xyxy"]), "--checkpoint", str(checkpoint),
                        "--device", a.device], check=True, cwd=script.parent,
                       env=dict(os.environ, MPLBACKEND="Agg"))
        with Image.open(path) as image:
            gray = np.array(image)
        raw = a.out / ("seg_" + path.name)
        mask = load_binary(raw, gray.shape)
        overlay(gray, mask, item["xyxy"]).save(a.out / ("overlay_" + path.name))
        review.append(dict(z=item["z"], mask=raw.name, status="pending"))
    write_json(a.out / "review.json", dict(ct_sha256=manifest["ct_sha256"],
               slice_range=[review[0]["z"], review[-1]["z"]], slices=review))


def export(a):
    ct = read_ct(a.ct)
    review = json.loads(a.review.read_text(encoding="utf-8"))
    if fingerprint(a.ct) != review["ct_sha256"]:
        raise ValueError("The CT differs from the volume used for preparation.")
    nx, ny, nz = ct.GetSize()
    start, stop = review["slice_range"]
    rows = review["slices"]
    if not (0 <= start <= stop < nz) or sorted(row["z"] for row in rows) != list(range(start, stop + 1)):
        raise ValueError("One decision is required for every slice in the declared extent.")
    stack = np.zeros((nz, ny, nx), dtype=np.uint8)
    for row in rows:
        if row["status"] != "accepted":
            raise ValueError(f"Slice {row['z']} still requires review.")
        path = (a.review.parent / row["mask"]).resolve(strict=True)
        if not path.is_relative_to(a.review.parent.resolve()):
            raise ValueError("Keep reviewed masks in the review directory or a subdirectory.")
        stack[row["z"]] = load_binary(path, (ny, nx))
    if a.out.exists():
        raise FileExistsError(a.out)
    label = sitk.GetImageFromArray(stack)
    label.CopyInformation(ct)
    sitk.WriteImage(label, str(a.out), True)
    check = sitk.ReadImage(str(a.out))
    if not np.array_equal(sitk.GetArrayFromImage(check), stack):
        raise ValueError("Voxel values changed on export.")
    for getter in ("GetOrigin", "GetDirection", "GetSpacing"):
        np.testing.assert_allclose(getattr(check, getter)(), getattr(ct, getter)(), atol=1e-5, rtol=0)
    print(f"Verified {int(stack.sum())} foreground voxels on the source CT grid.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, fn, paths in [
        ("prepare", prepare, ["ct", "boxes", "out"]),
        ("infer", infer, ["inputs", "medsam", "checkpoint", "out"]),
        ("export", export, ["ct", "review", "out"]),
    ]:
        cmd = commands.add_parser(name)
        for field in paths:
            cmd.add_argument("--" + field, type=Path, required=True)
        if name == "infer":
            cmd.add_argument("--device", default="cpu")
        cmd.set_defaults(run=fn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
