"""Check windowing, review status and spatial reconstruction on the supplied phantom."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import SimpleITK as sitk

from workflow import prepare, export, window


def check():
    np.testing.assert_array_equal(window(np.array([-1000, -160, 40, 240, 1000], dtype=np.int16)),
                                  [0, 0, 127, 255, 255])
    base = Path(__file__).resolve().parent
    source = base / "data" / "synthetic_ct.nii"
    ct = sitk.ReadImage(str(source))
    assert ct.GetSize() == (96, 72, 7)
    np.testing.assert_allclose(ct.GetSpacing(), [0.8, 0.9, 2.5], atol=1e-5)
    np.testing.assert_allclose(ct.GetOrigin(), [12, -20, 35], atol=1e-5)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = root / "inputs"
        prepare(SimpleNamespace(ct=source, boxes=base / "data" / "boxes.csv", out=inputs))
        manifest = json.loads((inputs / "inputs.json").read_text())
        assert [r["z"] for r in manifest["slices"]] == [2, 3, 4]
        rows = []
        for i, item in enumerate(manifest["slices"], 1):
            with Image.open(inputs / item["png"]) as image:
                raw = np.array(image)
            assert raw.shape == (72, 96) and raw[0, 0] == 0
            # Known mask for this I/O test. Each plane has a different foreground size.
            mask = np.zeros(raw.shape, dtype=np.uint8)
            mask[30:31+i, 41:44] = 1
            name = f"test_z{item['z']}.png"
            Image.fromarray(mask).save(root / name)
            rows.append(dict(z=item["z"], mask=name, status="accepted"))
        decision = dict(ct_sha256=manifest["ct_sha256"], slice_range=[2, 4], slices=rows)
        review = root / "review.json"
        args = SimpleNamespace(ct=source, review=review, out=root / "checked.nii.gz")
        rows[1]["status"] = "pending"
        review.write_text(json.dumps(decision))
        try:
            export(args)
        except ValueError as exc:
            assert "requires review" in str(exc)
        else:
            raise AssertionError("Export accepted a pending slice")
        rows[1]["status"] = "accepted"
        review.write_text(json.dumps(decision))
        export(args)
        result = sitk.ReadImage(str(args.out))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result).sum(axis=(1, 2)), [0, 0, 6, 9, 12, 0, 0])
        np.testing.assert_allclose(result.TransformIndexToPhysicalPoint((41, 30, 3)),
                                   ct.TransformIndexToPhysicalPoint((41, 30, 3)), atol=1e-5)
    print("Windowing, review gate, slice placement and NIfTI geometry passed.")


if __name__ == "__main__":
    check()
