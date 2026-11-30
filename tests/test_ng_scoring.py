import numpy as np
import pytest

from detected_pipeline.pretrained.ng_scoring import NgProbe, defect_grid, hottest_regions, normalised, positive_cells


def geometry(h, w, meta):
    valid = np.ones((h, w), bool)
    return {"shape": (h, w), "valid": valid, "bbox": (0, 0, w, h), "valid_crop": valid, "meta": meta}


def test_defect_grid_maps_mask_onto_letterboxed_cells():
    gt = np.zeros((448, 448), bool); gt[:28, :28] = True          # 448 -> 224: the first 14 x 14 cell, fully defect
    fraction = defect_grid(gt, geometry(448, 448, (0, 0, 224, 224)), 224, (16, 16))
    assert fraction.shape == (256,) and fraction[0] == pytest.approx(1.0) and fraction[1:].sum() == pytest.approx(0.0)
    gt = np.zeros((112, 224), bool); gt[:, :14] = True           # letterbox: 224 x 112 placed at rows 56..168
    fraction = defect_grid(gt, geometry(112, 224, (56, 0, 112, 224)), 224, (16, 16)).reshape(16, 16)
    assert fraction[4:12, 0].min() == pytest.approx(1.0) and fraction[:4].sum() == 0 and fraction[12:].sum() == 0


def test_positive_cells_keep_top_cells_of_every_ng():
    fraction = np.array([0, .2, .5, 1, 1, 0], float); dok = np.array([9, 1, 2, 3, 8, 7], float)
    assert positive_cells(fraction, dok, t99=5, min_cells=0).tolist() == [False, False, False, False, True, False]
    assert positive_cells(fraction, dok, t99=5, min_cells=3).tolist() == [False, False, True, True, True, False]
    assert not positive_cells(np.zeros(6), dok, t99=0, min_cells=3).any()


def test_hottest_regions_scale_back_to_the_full_frame():
    heat = np.zeros((50, 100), np.float32); heat[10:20, 30:40] = 1    # map at half resolution of a 100 x 200 crop
    valid = np.ones_like(heat, bool)
    mask, regions = hottest_regions(normalised(heat, valid), valid, .8, .5, (5, 7), (120, 220))
    ys, xs = np.nonzero(mask)
    assert len(regions) == 1 and regions[0]["rank"] == 1
    assert 25 <= ys.min() <= 28 and 43 <= ys.max() <= 46 and 63 <= xs.min() <= 66 and 81 <= xs.max() <= 84


def test_probe_raises_defect_patches_only():
    rng = np.random.default_rng(0)
    negatives = rng.normal(0, 1, (400, 8)).astype(np.float32)
    positives = (rng.normal(0, 1, (40, 8)) + np.r_[4, np.zeros(7)]).astype(np.float32)
    probe = NgProbe(positives, negatives, c=.1, beta=8, t99=1.0, device="cpu")
    import torch
    feats = torch.as_tensor(np.concatenate([negatives[:50], positives[:10]]))
    scores = probe.patch_scores(feats, np.zeros(60, np.float32))
    assert scores[:50].mean() < 1.0 and scores[50:].mean() > 6.0 and scores.max() <= 8.0


def _reference_apply(template, image):
    """RoiCropper.apply before the geometry cache (2026-11-22), for the equivalence test."""
    import cv2
    from detected_pipeline.pretrained.features import FILL_BGR
    h, w = image.shape[:2]
    mask = np.ones((h, w), bool) if template is None else (
        cv2.resize(template.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 if template.shape != (h, w) else template)
    ys, xs = np.where(mask)
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cropped = image[y1:y2, x1:x2].copy(); valid = mask[y1:y2, x1:x2]; cropped[~valid] = FILL_BGR
    return cropped, valid, (x1, y1, x2, y2), mask


@pytest.mark.parametrize("with_roi", [False, True])
def test_cached_roi_crop_and_crop_score_match_full_frame(tmp_path, with_roi):
    from detected_pipeline.pretrained.detector import PretrainedDetector
    from detected_pipeline.pretrained.features import RoiCropper
    from detected_pipeline.roi import write_image
    roi_path = None
    if with_roi:
        roi = np.zeros((40, 60), np.uint8); roi[5:30, 10:50] = 255; roi[10:15, 20:25] = 0
        roi_path = tmp_path / "roi.png"; write_image(roi_path, roi)
    cropper = RoiCropper(roi_path)
    rng = np.random.default_rng(0)
    for shape in ((40, 60), (80, 120), (40, 60)):              # repeated shape -> served from the cache
        image = rng.integers(0, 255, shape + (3,), dtype=np.uint8)
        cropped, valid, bbox = cropper.apply(image)
        ref_cropped, ref_valid, ref_bbox, ref_mask = _reference_apply(cropper.template, image)
        assert bbox == ref_bbox and np.array_equal(cropped, ref_cropped) and np.array_equal(valid, ref_valid)
        assert np.array_equal(cropper.mask_for_shape(shape), ref_mask)
        assert not cropper.mask_for_shape(shape).flags.writeable
    det = PretrainedDetector.__new__(PretrainedDetector)
    det.size, det.top_fraction = 224, 0.005
    det.categories = {"c": {"cropper": cropper}}
    for shape in ((40, 60), (80, 120)):
        map224 = rng.random((224, 224)).astype(np.float32)
        heat, valid = det.place("c", map224, shape)
        assert det.crop_score("c", map224, shape) == pytest.approx(det.image_score(heat, valid), abs=1e-6)
