import copy
import json
from pathlib import Path

import numpy as np
import pytest

from detected_pipeline.online_metrics import reviewed_metric_rows
from detected_pipeline.promotion import compare_models
from detected_pipeline.roi import write_image
from detected_pipeline.metric_support import SEGMENTATION_METRIC_VERSION, TOLERANCE_PIXELS


def ng(name, intersection=50, union=100, gt_pixels=100, detected=True):
    return dict(sample_id=name, label="NG", gt_status="valid", predicted_ng=detected,
                intersection=intersection, union=union, gt_pixels=gt_pixels,
                predicted_pixels=union + intersection - gt_pixels, iou=intersection / union,
                tolerant_matched_pixels=intersection,
                tolerant_total_pixels=gt_pixels+min(union-gt_pixels,gt_pixels),
                tolerant_agreement=intersection/(gt_pixels+min(union-gt_pixels,gt_pixels)),
                tolerance_pixels=TOLERANCE_PIXELS, segmentation_metric_version=SEGMENTATION_METRIC_VERSION)


def ok(name, alarm=False):
    return dict(sample_id=name, label="OK", gt_status="not_required", predicted_ng=alarm)


@pytest.mark.parametrize("change,expected,improved", [
    ("iou_only", "promote", ["tolerant_agreement_micro"]),
    ("recall_only", "promote", ["error_cost"]),
    ("small_fpr_gain", "promote", ["error_cost"]),
    ("equal", "reject", []),
    ("worse_iou", "promote", ["error_cost"]),
    ("worse_fp", "reject", ["tolerant_agreement_micro"]),
    ("worse_fn", "reject", []),
])
def test_cost_then_tolerance_gate(change, expected, improved):
    old = [ng("a"), ng("b", intersection=0, detected=False)] + [ok(str(i), i == 0) for i in range(200)]
    new = copy.deepcopy(old)
    if change in ("iou_only", "worse_fp"):
        new[0] = ng("a", intersection=60)
    if change == "recall_only":
        new[1]["predicted_ng"] = True  # detected with an empty mask: classification alone improves
    if change in ("small_fpr_gain", "worse_iou", "worse_fn"):
        new[2]["predicted_ng"] = False
    if change == "worse_iou": new[0] = ng("a", intersection=49)
    if change == "worse_fp": new[3]["predicted_ng"] = True
    if change == "worse_fn": new[0]["predicted_ng"] = False
    result = compare_models(old, new)
    assert result["decision"] == expected
    assert result["improved_metrics"] == improved
    if change == "small_fpr_gain":
        assert result["official"]["ok_false_positive_rate"] == .005
        assert result["candidate"]["ok_false_positive_rate"] == 0


@pytest.mark.parametrize("rows", [[], [ok("ok")], [ng("ng")],
                                    [ng("ng"), {**ok("ok"), "gt_status": "missing_prediction"}],
                                    [{"truth": "NG", "official": "NG", "shadow": "NG"}]])
def test_missing_metrics_and_legacy_state_cannot_promote(rows):
    assert compare_models(rows, rows)["decision"] == "reject"


def test_requires_same_unique_cohort():
    rows = [ng("a"), ok("b")]
    assert compare_models(rows, [ng("c"), ok("b")])["reason"] == "unpaired_samples"
    assert compare_models(rows * 2, rows * 2)["reason"] == "unpaired_samples"


def test_micro_counts_survive_resume_and_are_not_mean_batch_iou():
    old = [ng("small", 1, 1, 1), ng("large", 50, 100, 100), ok("ok")]
    new = [ng("small", 0, 1, 1), ng("large", 60, 100, 100), ok("ok")]
    result = compare_models(json.loads(json.dumps(old)), json.loads(json.dumps(new)))
    assert result["decision"] == "promote"  # macro IoU decreases, requested micro IoU increases
    assert result["official"]["iou_micro"] == pytest.approx(51 / 101)
    assert result["candidate"]["iou_micro"] == pytest.approx(60 / 101)
    assert result["candidate"]["mean_iou_all_ng"] < result["official"]["mean_iou_all_ng"]


def test_exact_iou_ratios_do_not_create_rounding_gains():
    old = [ng("a", 1, 3, 3), ok("ok")]
    new = [ng("a", 2, 6, 3), ok("ok")]
    assert compare_models(old, new)["decision"] == "reject"


def test_shadow_roi_miss_and_missing_mask_rules(tmp_path):
    roi = np.zeros((4, 4), bool); roi[:2, :2] = True
    gt = roi.copy(); gt[3, 3] = True
    image = tmp_path / "image.png"; mask = tmp_path / "gt.png"; rp = tmp_path / "roi.png"
    write_image(image, np.zeros((4, 4, 3), np.uint8))
    write_image(mask, gt.astype(np.uint8) * 255)
    write_image(rp, roi.astype(np.uint8) * 255)
    pred = tmp_path / "pred.png"; write_image(pred, np.ones((4, 4), np.uint8) * 255)
    record = dict(sample_id=str(image), image=str(image), truth="NG", gt_mask=str(mask),
                  official="OK", official_mask=str(pred), label_source="human_review")
    rows = reviewed_metric_rows([record], roi_mask=rp)
    result = compare_models(rows + [ok("normal")], rows + [ok("normal")])
    assert result["official"]["fn"] == 1
    assert result["official"]["iou_micro"] == 0
    assert result["official"]["union"] == 4
    outside = np.zeros((4, 4), np.uint8); outside[3, 3] = 255; write_image(mask, outside)
    record["official"] = "NG"
    assert reviewed_metric_rows([record], roi_mask=rp)[0]["label"] == "EXCLUDED"
    write_image(mask, gt.astype(np.uint8) * 255)
    pred.unlink()
    rows = reviewed_metric_rows([record], roi_mask=rp)
    assert compare_models(rows + [ok("ok")], rows + [ok("ok")])["reason"] == "insufficient_or_invalid_metrics"
    mask.unlink()
    rows = reviewed_metric_rows([record], roi_mask=rp)
    assert compare_models(rows + [ok("ok")], rows + [ok("ok")])["decision"] == "reject"


def test_shadow_does_not_use_pseudo_or_hidden_truth(tmp_path):
    rows = [dict(image="does-not-exist", truth="NG", hidden_truth="NG", official="NG",
                 label_source="sampling_pseudo_ok")]
    assert reviewed_metric_rows(rows) == []


@pytest.mark.parametrize("matched,expected", [(69, "reject"), (70, "promote"), (71, "promote")])
def test_twenty_percentage_point_boundary_with_higher_cost(matched, expected):
    old = [ng("a", 50), ok("b")]
    new = [ng("a", matched), ok("b", alarm=True)]
    result = compare_models(old, new)
    assert result["decision"] == expected
    assert result["checks"]["tolerance_gain_at_least_20_points"] == (expected == "promote")
    assert result["candidate"]["error_cost"] > result["official"]["error_cost"]
    if expected == "promote":
        assert result["reason"] == "tolerance_gain_at_least_20_points"


def test_large_tolerance_gain_can_offset_an_additional_miss():
    old = [ng("a", 10), ng("b", 10), ok("c")]
    new = [ng("a", 100), ng("b", 0, detected=False), ok("c")]
    result = compare_models(old, new)
    assert result["candidate"]["fn"] == 1
    assert result["decision"] == "promote"
    assert result["reason"] == "tolerance_gain_at_least_20_points"


def test_large_gain_still_requires_paired_valid_ok_and_ng():
    assert compare_models([ng("a", 10)], [ng("a", 100)])["decision"] == "reject"
    assert compare_models([ng("a", 10), ok("b")], [ng("other", 100), ok("b")])["decision"] == "reject"



GATE = {"min_recall": 0.95, "max_fpr": 0.05}


def _cohort(missed=0, alarms=0, inter=50, n_ng=20, n_ok=100):
    """n_ng NG (the first ``missed`` not detected, the rest IoU inter/100) and n_ok OK (the first ``alarms`` flagged)."""
    return ([ng(f"n{i}", intersection=inter, detected=i >= missed) for i in range(n_ng)]
            + [ok(f"o{i}", i < alarms) for i in range(n_ok)])


@pytest.mark.parametrize("candidate,official,expected,reason", [
    # both qualified -> equal classifiers, IoU decides (C would reject: official C 1, candidate C 6)
    (dict(missed=1, alarms=4, inter=80), dict(alarms=1), "promote", "equal_quality_better_iou"),
    (dict(missed=1, alarms=5, inter=80), dict(alarms=1), "promote", "equal_quality_better_iou"),   # 95 % / 5 % boundaries
    (dict(alarms=1, inter=50), dict(alarms=1), "reject", "equal_quality_no_iou_gain"),
    (dict(inter=40), dict(alarms=3), "reject", "equal_quality_no_iou_gain"),                     # lower C, worse IoU
    (dict(missed=2, inter=90), dict(alarms=1), "reject", "candidate_below_quality_gate"),         # recall 0.90
    (dict(alarms=6, inter=90), dict(alarms=1), "reject", "candidate_below_quality_gate"),         # FPR 6 %
    (dict(alarms=2, inter=40), dict(alarms=10), "promote", "official_below_quality_gate"),        # official FPR 10 %
])
def test_outer_ring_quality_gate_then_iou(candidate, official, expected, reason):
    result = compare_models(_cohort(**official), _cohort(**candidate), GATE)
    assert (result["decision"], result["reason"]) == (expected, reason)
    assert result["rule"] == "shadow_quality_gate_then_iou_v1" and result["quality_gate"] == GATE


def test_without_gate_the_cost_rule_still_applies():
    official, candidate = _cohort(alarms=1), _cohort(missed=1, alarms=4, inter=60)    # C 1 -> 6, T5 +7 points
    result = compare_models(official, candidate)
    assert result["rule"] == "shadow_cost_t5_capped_gain20_v3" and result["decision"] == "reject"
    assert result["candidate"]["error_cost"] > result["official"]["error_cost"]
    assert compare_models(official, candidate, GATE)["reason"] == "equal_quality_better_iou"   # the outer-ring rule switches


def test_quality_gate_still_requires_paired_valid_rows():
    assert compare_models(_cohort(), _cohort(n_ok=99), GATE)["reason"] == "unpaired_samples"
