"""Pretrained (cold-start) detector plugin: ADPretrain residual features + PatchCore.

Classification: image score = top 0.5% heat-map mean; NG when score >= image threshold.
  * ng_scoring disabled  the threshold is recalibrated by the lifecycle as confirmed NG accumulate
                         (``calibration.choose_image_threshold`` on the PatchCore scores)
  * ng_scoring enabled   confirmed NG of the YOLO training split train a linear probe whose response is added to every
                         patch distance (``pretrained.ng_scoring``); the threshold is the zero-NG quantile of the
                         calibration-OK scores under the probe, or (per category, from ``heldout_threshold_min_ng``
                         confirmed NG on) the usual rule on the calibration-split NG, which never train the probe.
Segmentation (NG images only):
  * mode hybrid   ``hybrid_regions`` on the score heat map (absolute q99.7 of calibration OK pixels vs 0.7 x peak)
  * mode hottest  per category heat source (score map / FeatureNorm pro_angle / FeatureNorm pro_norm / mean of two),
                  normalised by its own ROI min / max, region >= cut, polygons; computed on the ROI crop downscaled to
                  ``max_side`` (categories without an entry keep the hybrid rule)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detected_pipeline.calibration import DEFAULT_QUANTILES, choose_image_threshold, ladder_threshold, quantile_higher
from detected_pipeline.cache_identity import file_identity, fingerprint
from detected_pipeline.contracts import Decision, InferenceContext, PretrainedPrediction
from detected_pipeline.roi import read_image, write_image
from detected_pipeline.util import atomic_write_json, sha256_file, utc_now


def per_category(value: Any, category: str, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(category, value.get("default", default))
    return default if value is None else value


class PretrainedPatchCorePlugin:
    plugin_name = "adpretrain_patchcore_224_hybrid"
    plugin_version = "4"

    def __init__(self):
        self.loaded = False
        self.config: dict[str, Any] = {}
        self.detector = None
        self.thresholds: dict[str, dict[str, Any]] = {}
        self.cal_ok: dict[str, list[Path]] = {}
        self.ng_config: dict[str, Any] = {}
        self.segmentation: dict[str, Any] = {}
        self.probes: dict[str, Any] = {}
        self.ng_state: dict[str, dict[str, Any]] = {}
        self.extra_projectors: dict[str, Any] = {}

    # ------------------------------------------------------------------ setup
    def load(self, config: dict[str, Any]) -> None:
        from detected_pipeline.pretrained import PretrainedDetector
        from detected_pipeline.pretrained.features import FeatureNetworks
        self.config = dict(config)
        root = Path(config["project_root"])
        self.cache_root = Path(config["cache_root"]); self.results_root = Path(config["results_root"])
        self.roi_masks = {k: (root / v) for k, v in dict(config.get("roi_masks", {})).items()}
        self.rules = dict(config.get("thresholds", {}))
        self.segmentation = dict(config.get("segmentation", {}))
        self.ng_config = dict(config.get("ng_scoring", {}))
        self.boundary_ratio = float(config.get("boundary_ratio", 0.05))
        networks = FeatureNetworks(root / config["dino_weight"], root / config["angle_weight"],
                                   config.get("backbone", "dinov2-large"), config.get("device", "cuda:0"))
        self.detector = PretrainedDetector(networks, config)
        if self.hottest_mode() and any("fn_norm" in str(v.get("source", "")) for v in dict(self.segmentation.get("hottest", {})).values()):
            self.extra_projectors["fn_norm"] = networks.extra_projector(root / config["norm_weight"])
        self.model_version = "adpretrain224-" + sha256_file(root / config["angle_weight"])[:12]
        self.loaded = True

    def ng_scoring_enabled(self, category: str) -> bool:
        return bool(per_category(self.ng_config.get("enabled", False), category, False))

    def hottest_mode(self) -> bool:
        return self.segmentation.get("mode", "hybrid") == "hottest"

    def segmentation_rule(self, category: str) -> dict[str, Any] | None:
        """Hottest-region settings of the category, None = hybrid rule."""
        if not self.hottest_mode():
            return None
        rule = dict(self.segmentation.get("hottest", {})).get(category)
        return dict(rule) if rule else None

    def prepare_category(self, category: str, train_ok: list[Path], calibration_ok: list[Path]) -> dict[str, Any]:
        """Build the memory bank, score the calibration OK images and set the zero-NG thresholds."""
        cache = self.cache_root / category
        state = self.detector.build(category, train_ok, self.roi_masks.get(category), cache)
        self.cal_ok[category] = list(calibration_ok)
        scores_path = cache / "calibration_ok_scores.json"
        expected = [sha256_file(p) for p in calibration_ok]
        calibration_key = fingerprint({"bank": state["manifest"]["fingerprint"], "images": expected,
                                       "top_fraction": self.detector.top_fraction, "segmentation": self.segmentation,
                                       "rules": self.rules})
        cached = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else None
        if not cached or cached.get("calibration_key") != calibration_key:
            scores = [self.detector.score_image(category, p) for p in calibration_ok]
            pixels = self.detector.ok_pixel_sample(category, calibration_ok)
            cached = {"category": category, "fingerprint": state["manifest"]["fingerprint"], "sha256": expected, "calibration_key": calibration_key,
                      "images": [str(p) for p in calibration_ok], "scores": scores,
                      "pixel_threshold": quantile_higher(pixels, float(self.segmentation.get("pixel_quantile", 0.997)))}
            atomic_write_json(scores_path, cached)
        state["ok_scores"] = [float(s) for s in cached["scores"]]
        state["pixel_threshold"] = float(cached["pixel_threshold"])
        state["calibration_key"] = calibration_key
        threshold_path = cache / "thresholds.json"
        previous = json.loads(threshold_path.read_text(encoding="utf-8")) if threshold_path.exists() else None
        ng_identity = [file_identity(p) for p in (previous or {}).get("ng_images", [])]
        if previous and previous.get("calibration_key") == calibration_key and previous.get("ng_identity") == ng_identity:
            self.thresholds[category] = previous
        else:
            # Re-score the same confirmed calibration NG when model/config changes.
            self.calibrate(category, [Path(p) for p in (previous or {}).get("ng_images", [])])
        if self.ng_scoring_enabled(category):
            self._prepare_ng_scoring(category, calibration_ok, calibration_key)
            self.update_ng(category, [], [], 0)    # zero-NG threshold until the lifecycle hands over confirmed NG
        return state

    def calibrate(self, category: str, confirmed_ng: list[Path]) -> dict[str, Any]:
        """(Re)select the image threshold from calibration OK scores and the confirmed NG scores."""
        state = self.detector.categories[category]
        ng_scores = [self.detector.score_image(category, p) for p in confirmed_ng]
        result = choose_image_threshold(state["ok_scores"], ng_scores, self.rules, category)
        result.update({"image_threshold": result["threshold"], "pixel_threshold": state["pixel_threshold"], "calibration_key": state["calibration_key"],
                       "ng_images": [str(p) for p in confirmed_ng], "ng_identity": [file_identity(p) for p in confirmed_ng],
                       "ng_scores": ng_scores, "calibrated_at": utc_now()})
        self._store_threshold(category, result)
        return result

    def _store_threshold(self, category: str, result: dict[str, Any]) -> None:
        previous = self.thresholds.get(category, {})
        result["history"] = (previous.get("history") or []) + [{k: previous[k] for k in ("rule", "image_threshold", "calibration_ng", "calibrated_at") if k in previous}] if previous else []
        self.thresholds[category] = result
        atomic_write_json(self.cache_root / category / "thresholds.json", result)

    # ------------------------------------------------------------------ NG in the score
    def _prepare_ng_scoring(self, category: str, calibration_ok: list[Path], calibration_key: str) -> None:
        """Patch features / distances of the calibration OK (cached), t99, memory-bank negatives."""
        import torch
        state = self.detector.categories[category]; path = self.cache_root / category / "calibration_ok_features.npz"
        names = np.asarray([str(p) for p in calibration_ok])
        z = np.load(path, allow_pickle=False) if path.exists() else None
        if z is None or str(z["calibration_key"]) != calibration_key or list(z["paths"]) != list(names):
            feats, doks, shapes = [], [], []
            for p in calibration_ok:
                e = self.detector.embed(category, read_image(p))
                feats.append(e["feats"].cpu().numpy().astype(np.float16)); doks.append(e["dok"]); shapes.append(e["shape"]); grid = e["grid"]
            atomic_npz(path, feats=np.stack(feats), dok=np.stack(doks), shapes=np.asarray(shapes), grid=np.asarray(grid),
                       paths=names, calibration_key=np.asarray(calibration_key))
            z = np.load(path, allow_pickle=False)
        device = self.detector.device
        bank = np.asarray(state["patchcore"].anomaly_scorer.detection_features, np.float32)
        self.ng_state[category] = {
            "cal_feats": torch.as_tensor(z["feats"], device=device), "cal_dok": np.asarray(z["dok"], np.float32),
            "cal_shapes": [tuple(int(v) for v in s) for s in z["shapes"]], "grid": tuple(int(v) for v in z["grid"]),
            "t99": float(np.quantile(np.asarray(z["dok"], np.float64).reshape(-1), float(self.ng_config.get("positive_quantile", 0.99)))),
            "negatives": bank, "positives": {}}
        self.probes.pop(category, None)

    def _ok_scores(self, category: str, probe) -> list[float]:
        st = self.ng_state[category]; scores = []
        for i, shape in enumerate(st["cal_shapes"]):
            patch = st["cal_dok"][i] if probe is None else probe.patch_scores(st["cal_feats"][i], st["cal_dok"][i])
            heat, valid = self.detector.heat_from_patches(category, patch, st["grid"], shape)
            scores.append(self.detector.image_score(heat, valid))
        return scores

    def update_ng(self, category: str, train_ng: list[tuple[Path, Path]], calibration_ng: list[Path], confirmed_total: int) -> dict[str, Any]:
        """Retrain the probe on the training-split NG (image, internal mask) and reselect the image threshold."""
        from detected_pipeline.masks import internal_mask
        from detected_pipeline.pretrained.ng_scoring import NgProbe, defect_grid, positive_cells
        st = self.ng_state[category]; cfg = self.ng_config
        min_cells = int(cfg.get("min_cells_per_ng", 3))
        for image_path, mask_path in train_ng:
            key = str(image_path)
            if key not in st["positives"]:
                image = read_image(image_path); e = self.detector.embed(category, image)
                fraction = defect_grid(internal_mask(mask_path, image.shape[:2]), self.detector.geometry(category, image.shape[:2]),
                                       self.detector.size, e["grid"])
                keep = positive_cells(fraction, e["dok"], st["t99"], min_cells)
                st["positives"][key] = e["feats"][torch_index(keep)].cpu().numpy()
        positives = [st["positives"][str(p)] for p, _ in train_ng if len(st["positives"][str(p)])]
        probe = None
        if len(train_ng) >= int(cfg.get("min_train_ng", 5)) and positives:
            probe = NgProbe(np.concatenate(positives), st["negatives"], float(per_category(cfg.get("C"), category, 0.01)),
                            float(per_category(cfg.get("beta"), category, 8.0)), st["t99"], self.detector.device)
        if probe is None:
            self.probes.pop(category, None)
        else:
            self.probes[category] = probe
        ok_scores = self._ok_scores(category, probe)
        heldout_min = int(per_category(cfg.get("heldout_threshold_min_ng"), category, 0))
        use_heldout = probe is not None and heldout_min > 0 and confirmed_total >= heldout_min and len(calibration_ng) > 0
        ng_scores = [self.infer(category, read_image(p))["score"] for p in calibration_ng] if use_heldout else []
        if use_heldout and per_category(cfg.get("heldout_threshold_rule"), category, "ladder") == "ladder":
            # Held-out NG keep the OK-quantile ladder at any count: recall-first (>= 30 NG) would put the threshold at
            # the NG edge when OK and NG separate completely (outer ring: recall 1.00 -> 0.87 in the 2026-11-17 run).
            result = ladder_threshold(ok_scores, ng_scores, tuple(self.rules.get("ladder_quantiles", DEFAULT_QUANTILES)))
            result["category"] = category
        else:
            result = choose_image_threshold(ok_scores, ng_scores, self.rules, category)
        state = self.detector.categories[category]
        result.update({"image_threshold": result["threshold"], "pixel_threshold": state["pixel_threshold"], "calibration_key": state["calibration_key"],
                       "ng_images": [], "ng_identity": [], "calibrated_at": utc_now(), "ng_scoring": True,
                       "threshold_source": "heldout_ng" if use_heldout else "calibration_ok",
                       "probe": probe.summary() if probe else None, "probe_train_ng": len(train_ng),
                       "probe_train_ng_with_cells": len(positives), "heldout_ng": len(calibration_ng), "confirmed_ng": int(confirmed_total),
                       "heldout_ng_scores": ng_scores, "calibration_ok_scores_used": ok_scores})
        self._store_threshold(category, result)
        return {"probe_active": probe is not None, "rule": result["rule"], "image_threshold": float(result["threshold"]),
                "threshold_source": result["threshold_source"], "probe": result["probe"], "train_ng": len(train_ng),
                "heldout_ng": len(calibration_ng)}

    def state_key(self, category: str) -> str:
        """Identity of everything that changes per-image scores / masks (for the fixed-test cache)."""
        probe = self.probes.get(category)
        return fingerprint({"bank": self.detector.categories[category]["manifest"]["fingerprint"], "segmentation": self.segmentation,
                            "pixel_threshold": self.thresholds[category]["pixel_threshold"], "top_fraction": self.detector.top_fraction,
                            "ng_scoring": self.ng_config if self.ng_scoring_enabled(category) else None,
                            "probe": hashlib.sha256(probe.key).hexdigest()[:16] if probe else None, "version": self.plugin_version})

    # ------------------------------------------------------------------ inference
    def score(self, category: str, image_path: Path) -> float:
        return self.infer(category, read_image(image_path))["score"]

    def infer(self, category: str, image: np.ndarray, full_heat: bool = True) -> dict[str, Any]:
        """Score heat map and image score; keeps the single-pass embedding for segmentation.
        ``full_heat`` False: the image score comes from the ROI-crop heat (same values) and the full-frame heat map is
        built later by ``with_heat`` only when needed (NG images, visuals)."""
        if not self.ng_scoring_enabled(category) and self.segmentation_rule(category) is None:
            heat, valid = self.detector.heatmap(category, image)
            return {"score": self.detector.image_score(heat, valid), "heat": heat, "valid": valid, "embedded": None, "map224": None,
                    "shape": tuple(image.shape[:2])}
        e = self.detector.embed(category, image); probe = self.probes.get(category)
        patch = e["dok"] if probe is None else probe.patch_scores(e["feats"], e["dok"])
        map224 = self.detector.map224(category, patch, e["grid"])
        result = {"score": self.detector.crop_score(category, map224, e["shape"]), "heat": None, "valid": None, "embedded": e,
                  "map224": map224, "shape": e["shape"]}
        return self.with_heat(category, result) if full_heat else result

    def with_heat(self, category: str, result: dict[str, Any]) -> dict[str, Any]:
        if result["heat"] is None:
            result["heat"], result["valid"] = self.detector.place(category, result["map224"], result["shape"])
        return result

    def segment(self, category: str, result: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        from detected_pipeline.pretrained import hybrid_regions
        from detected_pipeline.pretrained.ng_scoring import hottest_regions, normalised
        result = self.with_heat(category, result)
        heat, valid = result["heat"], result["valid"]; rule = self.segmentation_rule(category)
        if rule is None:
            return hybrid_regions(heat, valid, float(self.thresholds[category]["pixel_threshold"]), float(self.segmentation.get("peak_fraction", 0.7)),
                                  int(self.segmentation.get("min_area", 128)), int(self.segmentation.get("max_regions", 3)))
        e = result["embedded"]; det = self.detector; max_side = int(self.segmentation.get("max_side", 512))
        g = det.geometry(category, e["shape"]); x1, y1, _, _ = g["bbox"]; vc = g["valid_crop"]
        maps = []
        for source in str(rule["source"]).split("+"):
            m224 = result["map224"] if source == "score" else det.featurenorm_map(e, self.extra_projectors.get(source) if source != "fn_angle" else None)
            maps.append(det.crop_map(category, m224, e["shape"], max_side))
        small_valid = cv2.resize(vc.astype(np.uint8), (maps[0].shape[1], maps[0].shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        norm = np.mean([normalised(m, small_valid) for m in maps], axis=0) if len(maps) > 1 else normalised(maps[0], small_valid)
        scale = maps[0].shape[1] / vc.shape[1]
        mask, regions = hottest_regions(norm, small_valid, float(rule["cut"]), scale, (x1, y1), e["shape"])
        return mask & valid, {"rule": "hottest_region", "source": rule["source"], "cut": float(rule["cut"]), "scale": scale, "regions": regions}

    def predict(self, image_path: Path, context: InferenceContext, image: np.ndarray | None = None) -> PretrainedPrediction:
        """``image``: the already decoded BGR image (read-ahead by the caller); None = read ``image_path``.
        Artifacts: NG images get the full-frame score map, mask, regions.json (and overlay.png with ``save_overlay``);
        OK images get the compact artifacts unless ``save_ok_full_artifacts``: the letterboxed 224 score map and an empty
        mask (both non-empty files, as the prediction contract requires; nothing downstream reads OK-image maps)."""
        if not self.loaded or context.category not in self.thresholds:
            raise RuntimeError(f"category not prepared: {context.category}")
        thresholds = self.thresholds[context.category]
        started = time.perf_counter()
        image = read_image(image_path) if image is None else image
        full_ok = bool(self.config.get("save_ok_full_artifacts", False))
        result = self.infer(context.category, image, full_heat=full_ok); score = result["score"]
        image_threshold = float(thresholds["image_threshold"])
        is_ng = score >= image_threshold
        stats: dict[str, Any] = {"regions": []}
        mask = None
        if is_ng:
            mask, stats = self.segment(context.category, result)
        latency = (time.perf_counter() - started) * 1000.0
        output = self.results_root / context.category / context.sample_id
        output.mkdir(parents=True, exist_ok=True)
        heat_path, mask_path = output / "pixel_score.npy", output / "binary_mask.png"
        if is_ng or full_ok or result["map224"] is None:     # legacy path (no probe, hybrid rule) has only the full map
            result = self.with_heat(context.category, result)
            np.save(heat_path, result["heat"])
            write_image(mask_path, (mask if mask is not None else np.zeros(result["heat"].shape, bool)).astype(np.uint8) * 255)
            space = "full_frame"
        else:
            np.save(heat_path, result["map224"])
            write_image(mask_path, np.zeros(result["shape"], np.uint8))
            space = "letterbox_224"
        atomic_write_json(output / "regions.json", {"image_score": score, "image_threshold": image_threshold, "decision": "NG" if is_ng else "OK",
                                                    "pixel_score_space": space, **stats})
        if is_ng and bool(self.config.get("save_overlay", False)):
            self._save_visual(image, result["heat"], result["valid"], mask, stats, output / "overlay.png")
        boundary = abs(score - image_threshold) <= abs(image_threshold) * self.boundary_ratio
        decision = Decision.NG if is_ng else Decision.OK
        return PretrainedPrediction(
            sample_id=context.sample_id, category=context.category,
            feature_norm_score=score, feature_norm_decision=decision,
            patchcore_score=score, patchcore_decision=decision, final_decision=decision,
            is_boundary=bool(boundary), is_conflict=False,
            pixel_score_map_path=str(heat_path), binary_mask_path=str(mask_path),
            thresholds_used={"image_threshold": image_threshold, "pixel_threshold": float(thresholds["pixel_threshold"]),
                             "peak_fraction": float(self.segmentation.get("peak_fraction", 0.7)),
                             "top_fraction": self.detector.top_fraction, "calibration_ng": float(thresholds.get("calibration_ng", 0)),
                             "ng_probe": float(context.category in self.probes)},
            latency_ms=latency, plugin_name=self.plugin_name, plugin_version=self.plugin_version, model_version=self.model_version,
        )

    @staticmethod
    def _save_visual(image, heat, valid, mask, stats, path: Path) -> None:
        values = heat[valid]; low, high = float(values.min()), float(values.max())
        normalized = np.zeros(heat.shape, np.uint8)
        if high > low:
            normalized[valid] = np.round((values - low) / (high - low) * 255).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.6, colored, 0.4, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
        for region in stats.get("regions", []):
            x1, y1, x2, y2 = region["bbox_xyxy"]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(overlay, f"#{region['rank']} {region['peak']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        write_image(path, overlay)

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": self.loaded and self.detector is not None, "plugin": self.plugin_name, "model_version": getattr(self, "model_version", None)}

    def close(self) -> None:
        self.detector = None; self.loaded = False; self.probes = {}; self.ng_state = {}; self.extra_projectors = {}
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass


def torch_index(keep: np.ndarray):
    import torch
    return torch.as_tensor(np.nonzero(keep)[0], dtype=torch.long)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays); tmp.replace(path)


def create_plugin() -> PretrainedPatchCorePlugin:
    return PretrainedPatchCorePlugin()
