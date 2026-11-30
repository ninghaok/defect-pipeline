"""ADPretrain residual features + PatchCore memory bank, single 224 view (the validated cold-start setting).

Per category:
  train OK  -> 32 k-center reference images (residual references) + PatchCore memory bank (all other OK, coreset)
  heat map  -> nearest-neighbour distance of every projected residual patch to the memory bank, upsampled
  score     -> mean of the top ``top_fraction`` heat-map pixels inside the ROI
The memory bank is cached on disk so a restart only re-encodes the 32 reference images.

``embed`` runs the same chain once and keeps the intermediate results (patch features, patch distances, projected
residuals) so the NG probe and the FeatureNorm segmentation map reuse the single DINOv2 pass; ``heat_from_patches``
turns any per-patch score into the full-frame heat map exactly as ``heatmap`` does.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset

from detected_pipeline.roi import read_image
from detected_pipeline.cache_identity import file_identity
from detected_pipeline.util import atomic_write_json, sha256_file

from .features import FeatureNetworks, RoiCropper, letterbox, unbox


def init_seeds(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def top_fraction_mean(values: np.ndarray, fraction: float) -> float:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    count = max(1, int(np.ceil(flat.size * fraction)))
    return float(np.partition(flat, flat.size - count)[-count:].mean(dtype=np.float64))


class _SupportDataset(Dataset):
    def __init__(self, paths, size, transform, cropper):
        self.paths, self.size, self.transform, self.cropper = list(paths), size, transform, cropper

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image, _, _ = self.cropper.apply(read_image(self.paths[index]))
        boxed, _ = letterbox(image, self.size)
        return self.transform(boxed), 0, torch.zeros((1, self.size, self.size)), "normal"


class PretrainedDetector:
    def __init__(self, networks: FeatureNetworks, settings: dict[str, Any]):
        self.networks = networks
        self.size = int(settings.get("image_size", 224))
        self.reference_size = int(settings.get("reference_size", 32))
        self.coreset = float(settings.get("coreset_percentage", 0.02))
        self.top_fraction = float(settings.get("top_fraction", 0.005))
        self.seed = int(settings.get("seed", 42))
        self.batch_size = int(settings.get("batch_size", 4))
        self.kcenter_batch_size = int(settings.get("kcenter_batch_size", 16))
        self.device = networks.device
        self.categories: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ building
    def select_kcenter(self, paths: list[Path], count: int, cropper: RoiCropper) -> tuple[list[Path], list[dict]]:
        if len(paths) < count:
            raise ValueError(f"k-center needs {count} images, only {len(paths)} available")
        vectors = []
        for start in range(0, len(paths), self.kcenter_batch_size):
            chunk = paths[start:start + self.kcenter_batch_size]
            batch = torch.cat([self.networks.tensor(cropper.apply(read_image(p))[0], self.size)[0] for p in chunk])
            vectors.append(self.networks.global_descriptor(batch))
        features = torch.cat(vectors, 0)
        centroid = torch.nn.functional.normalize(features.mean(0, keepdim=True), dim=1)
        first = int((features @ centroid.T).squeeze(1).argmax())
        selected = [first]; minimum = 1.0 - (features @ features[first])
        steps = [{"rank": 1, "image": str(paths[first]), "distance": 0.0}]
        while len(selected) < count:
            minimum[selected] = -1.0
            index = int(minimum.argmax()); steps.append({"rank": len(selected) + 1, "image": str(paths[index]), "distance": float(minimum[index])})
            selected.append(index); minimum = torch.minimum(minimum, 1.0 - (features @ features[index]))
        return sorted((paths[i] for i in selected), key=str), steps

    def reference_bank(self, paths: list[Path], cropper: RoiCropper):
        out = [[], [], [], []]
        for path in paths:
            tensor, _ = self.networks.tensor(cropper.apply(read_image(path))[0], self.size)
            for destination, feature in zip(out, self.networks.patch_features(tensor)):
                destination.append(feature.detach())
        return tuple(torch.cat(x) for x in out)

    def _new_patchcore(self):
        from ad_models.patchcore import get_patchcore
        return get_patchcore(self.networks.encoder, self.networks.projector, device=self.device, residual=True,
                             input_shape=(3, self.size, self.size), nn_backend="torch", nn_query_chunk_size=2048,
                             coreset_percentage=self.coreset)

    def build(self, category: str, train_ok: list[Path], roi_path: Path | None, cache_dir: Path) -> dict[str, Any]:
        """Build (or restore from ``cache_dir``) the per-category reference bank and memory bank."""
        cropper = RoiCropper(roi_path)
        train_ok = sorted({sha256_file(p): p for p in train_ok}.values(), key=str)
        identity = {"images": [file_identity(p) for p in train_ok], "roi": sha256_file(roi_path) if roi_path else None,
                    "image_size": self.size, "reference_size": self.reference_size, "coreset": self.coreset, "seed": self.seed,
                    "networks": self.networks.cache_identity, "schema": 2}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path, bank_path = cache_dir / "bank_manifest.json", cache_dir / "memory_bank.npy"
        started = time.perf_counter()
        init_seeds(self.seed)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if manifest and manifest.get("fingerprint") == fingerprint and bank_path.exists():
            references = [Path(p) for p in manifest["references"]]
            bank = self.reference_bank(references, cropper)
            patchcore = self._new_patchcore()
            patchcore.anomaly_scorer.fit(detection_features=[np.load(bank_path)])
            restored = True
        else:
            references, steps = self.select_kcenter(train_ok, self.reference_size, cropper)
            support = [p for p in train_ok if p not in set(references)]
            bank = self.reference_bank(references, cropper)
            patchcore = self._new_patchcore()
            loader = DataLoader(_SupportDataset(support, self.size, self.networks.transform, cropper),
                                batch_size=self.batch_size, shuffle=False, num_workers=0)
            patchcore.fit(loader, bank, category, aligned=False)
            features = np.asarray(patchcore.anomaly_scorer.detection_features, dtype=np.float32)
            np.save(bank_path, features)
            manifest = {"category": category, "fingerprint": fingerprint, "references": [str(p) for p in references],
                        "kcenter_steps": steps, "support_images": len(support), "memory_bank_patches": int(features.shape[0]),
                        "settings": identity}
            atomic_write_json(manifest_path, manifest)
            restored = False
        state = {"cropper": cropper, "references": references, "bank": bank, "patchcore": patchcore,
                 "manifest": manifest, "setup_seconds": time.perf_counter() - started, "restored": restored}
        self.categories[category] = state
        return state

    # ------------------------------------------------------------------ inference
    @torch.inference_mode()
    def heatmap(self, category: str, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Full-frame heat map and valid (ROI) mask for one BGR image."""
        state = self.categories[category]
        cropped, valid_crop, (x1, y1, x2, y2) = state["cropper"].apply(image)
        tensor, meta = self.networks.tensor(cropped, self.size)
        _, maps = state["patchcore"]._predict(tensor, state["bank"])
        crop_heat = unbox(np.asarray(maps[0], np.float32), cropped.shape[:2], meta)
        floor = float(crop_heat[valid_crop].min())
        crop_heat[~valid_crop] = floor
        heat = np.full(image.shape[:2], floor, np.float32); heat[y1:y2, x1:x2] = crop_heat
        valid = np.zeros(image.shape[:2], bool); valid[y1:y2, x1:x2] = valid_crop
        return heat, valid

    def image_score(self, heat: np.ndarray, valid: np.ndarray) -> float:
        return top_fraction_mean(heat[valid], self.top_fraction)

    def score_image(self, category: str, path: Path) -> float:
        heat, valid = self.heatmap(category, read_image(path))
        return self.image_score(heat, valid)

    # ------------------------------------------------------------------ single-pass analysis (NG scoring, segmentation)
    def geometry(self, category: str, shape: tuple[int, int]) -> dict[str, Any]:
        """ROI crop + letterbox geometry of a full-frame shape (identical to RoiCropper.apply / letterbox)."""
        state = self.categories[category]; cache = state.setdefault("geometry", {}); shape = (int(shape[0]), int(shape[1]))
        if shape not in cache:
            valid, bbox, valid_crop, all_valid = state["cropper"]._cached(shape)
            meta = letterbox(np.zeros(valid_crop.shape + (3,), np.uint8), self.size)[1]
            cache[shape] = {"shape": shape, "valid": valid, "bbox": bbox, "valid_crop": valid_crop, "meta": meta, "all_valid": all_valid}
        return cache[shape]

    def crop_score(self, category: str, map224: np.ndarray, shape: tuple[int, int]) -> float:
        """Image score from the 224 map without building the full-frame heat map: the top fraction of the ROI-crop heat
        inside the ROI is exactly the set of values ``image_score(*place(...))`` uses."""
        g = self.geometry(category, shape); vc = g["valid_crop"]
        crop_heat = unbox(map224, vc.shape, g["meta"])
        return top_fraction_mean(crop_heat if g["all_valid"] else crop_heat[vc], self.top_fraction)

    @torch.inference_mode()
    def embed(self, category: str, image: np.ndarray) -> dict[str, Any]:
        """One DINOv2 pass -> PatchCore patch features (h*w, C) and distances d_OK (h*w,), plus the residual and projected
        layers (for FeatureNorm).  The patch features and d_OK are those of ``PatchCore._embed`` / ``_predict``."""
        state = self.categories[category]; pc = state["patchcore"]
        cropped, _, _ = state["cropper"].apply(image)
        tensor, _ = self.networks.tensor(cropped, self.size)
        from ad_models.patchcore.utils import get_matched_ref_features, get_residual_features
        layers = self.networks.encoder.encode_image_from_tensors(tensor.to(torch.float).to(self.device), shape="img")
        residual = get_residual_features(layers, get_matched_ref_features(layers, state["bank"]))
        projected = self.networks.projector(*residual)
        feats = [pc.patch_maker.patchify(x.to(torch.float), return_spatial_info=True) for x in projected[-3:]]
        shapes = [x[1] for x in feats]; feats = [x[0] for x in feats]; ref = shapes[0]
        for i in range(1, len(feats)):        # same resampling of the coarser layers as PatchCore._embed
            f = feats[i].reshape(feats[i].shape[0], shapes[i][0], shapes[i][1], *feats[i].shape[2:]).permute(0, -3, -2, -1, 1, 2)
            base = f.shape; f = f.reshape(-1, *f.shape[-2:])
            f = F.interpolate(f.unsqueeze(1), size=(ref[0], ref[1]), mode="bilinear", align_corners=False).squeeze(1)
            f = f.reshape(*base[:-2], ref[0], ref[1]).permute(0, -2, -1, 1, 2, 3)
            feats[i] = f.reshape(len(f), -1, *f.shape[-3:])
        feats = [x.reshape(-1, *x.shape[-3:]) for x in feats]
        patches = pc.forward_modules["preadapt_aggregator"](pc.forward_modules["preprocessing"](feats))
        dok = np.asarray(pc.anomaly_scorer.predict([patches.detach().cpu().numpy()])[0], np.float32)
        return {"feats": patches.detach().float(), "dok": dok, "grid": (int(ref[0]), int(ref[1])),
                "residual": residual, "projected": projected, "shape": tuple(image.shape[:2])}

    def heat_from_patches(self, category: str, patch_scores: np.ndarray, grid: tuple[int, int],
                          shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Per-patch scores -> full-frame heat map and ROI mask, the same steps as ``heatmap``."""
        return self.place(category, self.map224(category, patch_scores, grid), shape)

    def map224(self, category: str, patch_scores: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
        """Per-patch scores -> 224 canvas (bilinear upsampling + Gaussian sigma 4 of the PatchCore segmentor)."""
        pc = self.categories[category]["patchcore"]
        out = pc.anomaly_segmentor.convert_to_segmentation(np.asarray(patch_scores, np.float32).reshape(1, *grid))[0]
        return np.asarray(out, np.float32)

    def place(self, category: str, map224: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Letterboxed 224 map -> full frame (outside the ROI = ROI minimum), as in ``heatmap``."""
        g = self.geometry(category, shape); x1, y1, x2, y2 = g["bbox"]; vc = g["valid_crop"]
        crop_heat = unbox(map224, vc.shape, g["meta"])
        floor = float(crop_heat[vc].min()); crop_heat[~vc] = floor
        heat = np.full(g["shape"], floor, np.float32); heat[y1:y2, x1:x2] = crop_heat
        return heat, g["valid"]

    @torch.inference_mode()
    def featurenorm_map(self, embedded: dict[str, Any], projector=None, sigma: float = 4.0) -> np.ndarray:
        """ADPretrain FeatureNorm map on the 224 canvas: per layer sqrt(|z| + 1) - 1, bilinear to 224, layer mean,
        Gaussian sigma 4.  ``projector`` None = reuse the PatchCore (pro_angle) projection of ``embed``."""
        layers = embedded["projected"] if projector is None else projector(*embedded["residual"])
        score = torch.zeros((1, 1, self.size, self.size), device=self.device)
        for z in layers:
            v = torch.sqrt(z.permute(0, 2, 3, 1).norm(dim=-1) + 1) - 1
            score += F.interpolate(v[:, None].float(), size=(self.size, self.size), mode="bilinear", align_corners=True)
        return gaussian_filter((score / len(layers))[0, 0].cpu().numpy(), sigma).astype(np.float32)

    def crop_map(self, category: str, map224: np.ndarray, shape: tuple[int, int], max_side: int) -> np.ndarray:
        """Letterboxed 224 map -> ROI-crop map downscaled so its longer side is <= max_side (segmentation only)."""
        g = self.geometry(category, shape); ch, cw = g["valid_crop"].shape; s = min(1.0, max_side / max(ch, cw))
        top, left, nh, nw = g["meta"]
        return cv2.resize(map224[top:top + nh, left:left + nw], (max(1, round(cw * s)), max(1, round(ch * s))), interpolation=cv2.INTER_LINEAR)

    def ok_pixel_sample(self, category: str, paths: list[Path], per_image: int = 20000) -> np.ndarray:
        rng = np.random.default_rng(self.seed); samples = []
        for path in paths:
            heat, valid = self.heatmap(category, read_image(path)); values = heat[valid]
            samples.append(values if values.size <= per_image else rng.choice(values, per_image, replace=False))
        return np.concatenate(samples)
