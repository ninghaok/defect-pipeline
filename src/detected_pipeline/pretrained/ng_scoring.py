"""Confirmed NG in the pretrained score ("M2" linear probe) and hottest-region segmentation.

Probe (validated offline and in the closed-loop simulation, see docs/LIFECYCLE.md):
  positives   defect cells of the training-split confirmed NG: GT mask -> ROI crop -> letterbox -> feature grid,
              cells with defect fraction > 0 and d_OK > t99 (q99 of calibration-OK patch distances), and at least the
              ``min_cells`` highest-d_OK defect cells of every NG
  negatives   every patch of the PatchCore memory bank
  model       L2 logistic regression on standardised patch features, balanced classes
  score       s = d_OK + beta * t99 * sigmoid(w . x + b), then the usual upsampling / top-fraction image score
Segmentation of NG images: the chosen heat source normalised by its own ROI min / max, region >= cut, polygons.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch


def defect_grid(gt: np.ndarray, geometry: dict[str, Any], size: int, grid: tuple[int, int]) -> np.ndarray:
    """Fraction of defect pixels in every feature cell (row-major, as the PatchCore patches)."""
    if gt.shape != geometry["shape"]:
        gt = cv2.resize(gt.astype(np.uint8), (geometry["shape"][1], geometry["shape"][0]), interpolation=cv2.INTER_NEAREST) > 0
    x1, y1, x2, y2 = geometry["bbox"]; top, left, nh, nw = geometry["meta"]
    crop = (gt[y1:y2, x1:x2] & geometry["valid_crop"]).astype(np.float32)
    canvas = np.zeros((size, size), np.float32)
    canvas[top:top + nh, left:left + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    gh, gw = grid
    return canvas.reshape(gh, size // gh, gw, size // gw).mean((1, 3)).reshape(-1)


def positive_cells(fraction: np.ndarray, dok: np.ndarray, t99: float, min_cells: int) -> np.ndarray:
    """Defect cells above t99, plus the ``min_cells`` highest-d_OK defect cells (every NG contributes)."""
    defect = fraction > 0
    keep = defect & (dok > t99)
    if min_cells > 0 and defect.any():
        ranked = np.where(defect, dok, -np.inf)
        keep[np.argsort(ranked)[::-1][:min(min_cells, int(defect.sum()))]] = True
    return keep


class NgProbe:
    """Logistic probe on patch features; ``patch_scores`` adds its bounded response to d_OK."""

    def __init__(self, positives: np.ndarray, negatives: np.ndarray, c: float, beta: float, t99: float, device: str):
        from sklearn.linear_model import LogisticRegression
        x = np.concatenate([positives, negatives]).astype(np.float32)
        y = np.r_[np.ones(len(positives)), np.zeros(len(negatives))]
        mean, std = x.mean(0), x.std(0) + 1e-6
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit((x - mean) / std, y)
        self.beta, self.t99, self.c = float(beta), float(t99), float(c)
        self.positives, self.negatives = len(positives), len(negatives)
        as_tensor = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
        self.mean, self.std, self.w = as_tensor(mean), as_tensor(std), as_tensor(model.coef_[0])
        self.b = float(model.intercept_[0])
        self.key = np.round(np.r_[model.coef_[0], model.intercept_, mean, std], 6).tobytes()

    @torch.inference_mode()
    def patch_scores(self, feats: torch.Tensor, dok: np.ndarray) -> np.ndarray:
        """feats (n, C) on the probe device, dok (n,) -> new patch scores (n,)."""
        logit = ((feats.float() - self.mean) / self.std) @ self.w + self.b
        return np.asarray(dok, np.float32) + self.beta * self.t99 * torch.sigmoid(logit).cpu().numpy().astype(np.float32)

    def summary(self) -> dict[str, Any]:
        return {"beta": self.beta, "C": self.c, "t99": self.t99, "positive_patches": self.positives, "negative_patches": self.negatives}


def normalised(heat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = float(heat[valid].min()), float(heat[valid].max())
    out = np.zeros(heat.shape, np.float32)
    if hi > lo:
        out[valid] = (heat[valid] - lo) / (hi - lo)
    return out


def hottest_regions(norm: np.ndarray, valid: np.ndarray, cut: float, scale: float, offset: tuple[int, int],
                    full_shape: tuple[int, int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Region >= cut of a [0, 1] map given at ``scale`` of the full frame (top-left at ``offset`` = (x, y)), drawn back
    as filled polygons on the full frame.  Returns (mask, regions ranked by peak)."""
    binary = ((norm >= cut) & valid).astype(np.uint8)
    found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros(full_shape, np.uint8); regions = []
    for contour in found:
        poly = cv2.approxPolyDP(contour, max(1.0, 0.005 * cv2.arcLength(contour, True)), True)
        component = np.zeros(binary.shape, np.uint8); cv2.drawContours(component, [contour], -1, 1, -1)
        peak = float(norm[component.astype(bool)].max()) if component.any() else 0.0
        pts = np.round(poly.reshape(-1, 2) / scale + np.asarray(offset)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        x, y, w, h = cv2.boundingRect(pts)
        regions.append({"peak": peak, "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)], "points": int(len(pts))})
    regions.sort(key=lambda r: r["peak"], reverse=True)
    for rank, region in enumerate(regions, start=1):
        region["rank"] = rank
    return mask.astype(bool), regions
