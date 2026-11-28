"""Multimodal fusion classifier, calibration wrapper, and model bundle I/O."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.constants import (
    CLIP_EMBEDDING_DIM,
    DOMAIN_FEATURE_DIM,
    LABEL_FAKE,
    LABEL_MAPPING,
    LABEL_REAL,
    SIMILARITY_FEATURE_DIM,
    TEXT_EMBEDDING_DIM,
    UNCERTAIN_FAKE_PROB_HIGH,
    UNCERTAIN_FAKE_PROB_LOW,
)


FEATURE_BLOCK_DIMS = {
    "text": TEXT_EMBEDDING_DIM,
    "image": CLIP_EMBEDDING_DIM,
    "similarity": SIMILARITY_FEATURE_DIM,
    "domain": DOMAIN_FEATURE_DIM,
}


def get_feature_slices(feature_order: Sequence[str]) -> Dict[str, slice]:
    """Return exact column slices for each modality in feature_order."""
    slices: Dict[str, slice] = {}
    offset = 0
    for block in feature_order:
        if block not in FEATURE_BLOCK_DIMS:
            raise ValueError(f"Unknown feature block: {block}")
        dim = FEATURE_BLOCK_DIMS[block]
        slices[block] = slice(offset, offset + dim)
        offset += dim
    return slices


def get_expected_dim(feature_order: Sequence[str]) -> int:
    return sum(FEATURE_BLOCK_DIMS[b] for b in feature_order)


def assemble_features(
    feature_order: Sequence[str],
    text_features: Optional[np.ndarray] = None,
    image_features: Optional[np.ndarray] = None,
    similarity_features: Optional[np.ndarray] = None,
    domain_features: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Assemble multimodal feature matrix strictly following feature_order."""
    block_map = {
        "text": text_features,
        "image": image_features,
        "similarity": similarity_features,
        "domain": domain_features,
    }
    arrays: List[np.ndarray] = []
    for block in feature_order:
        arr = block_map.get(block)
        if arr is None:
            raise ValueError(f"Missing required feature block '{block}' for order {list(feature_order)}")
        arr2d = np.asarray(arr, dtype=np.float32)
        if arr2d.ndim == 1:
            arr2d = arr2d.reshape(1, -1)
        expected = FEATURE_BLOCK_DIMS[block]
        if arr2d.shape[1] != expected:
            raise ValueError(f"Feature block '{block}' expected {expected} dims, got {arr2d.shape[1]}")
        arrays.append(arr2d)

    combined = np.concatenate(arrays, axis=1)
    if not np.all(np.isfinite(combined)):
        raise ValueError("Assembled feature matrix contains NaN or Inf values.")
    return combined


class PlattCalibratedLinearModel:
    """Wraps a Pipeline(StandardScaler, LogisticRegression) with optional Platt temperature scaling."""

    def __init__(
        self,
        pipeline: Pipeline,
        platt_scale: float = 1.0,
        platt_bias: float = 0.0,
    ) -> None:
        if platt_scale <= 0:
            raise ValueError("platt_scale must be strictly positive to preserve monotonicity.")
        self.pipeline = pipeline
        self.platt_scale = float(platt_scale)
        self.platt_bias = float(platt_bias)
        self.classes_ = np.asarray(pipeline.named_steps["classifier"].classes_)

    @property
    def scaler(self) -> StandardScaler:
        return self.pipeline.named_steps["scaler"]

    @property
    def classifier(self) -> LogisticRegression:
        return self.pipeline.named_steps["classifier"]

    def fit_platt(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "PlattCalibratedLinearModel":
        """Fit 1D Platt scaling on raw decision scores using validation calibration data only."""
        raw_logits = self.pipeline.decision_function(X_cal).reshape(-1, 1)
        lr_cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr_cal.fit(raw_logits, y_cal)
        scale = float(lr_cal.coef_[0, 0])
        bias = float(lr_cal.intercept_[0])
        if scale > 0:
            self.platt_scale = scale
            self.platt_bias = bias
        else:
            self.platt_scale = 1.0
            self.platt_bias = 0.0
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        raw = self.pipeline.decision_function(X)
        return self.platt_scale * raw + self.platt_bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.decision_function(X), -50.0, 50.0)
        p_pos = 1.0 / (1.0 + np.exp(-z))
        p_neg = 1.0 - p_pos
        return np.column_stack([p_neg, p_pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def classify_with_uncertainty(
    prob_fake: float,
    low_thresh: float = UNCERTAIN_FAKE_PROB_LOW,
    high_thresh: float = UNCERTAIN_FAKE_PROB_HIGH,
) -> dict:
    """Convert P(Fake) into predicted class and uncertainty status."""
    prob_fake = float(prob_fake)
    prob_real = float(1.0 - prob_fake)
    raw_class = LABEL_FAKE if prob_fake >= 0.5 else LABEL_REAL
    raw_label = LABEL_MAPPING[raw_class]

    if low_thresh <= prob_fake <= high_thresh:
        status = "Uncertain"
        display_verdict = "Uncertain / Needs Verification"
    elif prob_fake > high_thresh:
        status = "Confident"
        display_verdict = "Potentially Fake"
    else:
        status = "Confident"
        display_verdict = "Likely Real"

    return {
        "predicted_class": raw_class,
        "predicted_label": raw_label,
        "status": status,
        "display_verdict": display_verdict,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "confidence": max(prob_fake, prob_real),
    }


def save_model_bundle(
    bundle_dir: Path,
    multimodal_model: PlattCalibratedLinearModel,
    text_fallback_model: PlattCalibratedLinearModel,
    manifest: dict,
) -> Path:
    """Persist multimodal classifier, text fallback classifier, and JSON manifest."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(multimodal_model, bundle_dir / "multimodal_classifier.pkl")
    joblib.dump(text_fallback_model, bundle_dir / "text_only_classifier.pkl")
    manifest = dict(manifest)
    manifest.setdefault("saved_at_utc", datetime.now(timezone.utc).isoformat())
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def load_model_bundle(bundle_dir: Path) -> tuple[PlattCalibratedLinearModel, PlattCalibratedLinearModel, dict]:
    """Load and validate multimodal model bundle and manifest."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    mm_path = bundle_dir / "multimodal_classifier.pkl"
    txt_path = bundle_dir / "text_only_classifier.pkl"

    for p in (manifest_path, mm_path, txt_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required model bundle artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mm_model = joblib.load(mm_path)
    txt_model = joblib.load(txt_path)

    expected_dim = int(manifest["feature_dim"])
    actual_dim = int(mm_model.classifier.coef_.shape[1])
    if actual_dim != expected_dim:
        raise ValueError(
            f"Manifest feature_dim ({expected_dim}) != multimodal classifier coef dim ({actual_dim})"
        )
    if list(mm_model.classes_) != [LABEL_FAKE, LABEL_REAL]:
        raise ValueError(f"Unexpected multimodal classifier classes_: {mm_model.classes_}")
    if list(txt_model.classes_) != [LABEL_FAKE, LABEL_REAL]:
        raise ValueError(f"Unexpected text fallback classifier classes_: {txt_model.classes_}")

    return mm_model, txt_model, manifest
