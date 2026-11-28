"""Validated SHAP explainability for v2 linear models and v3 gated neural ensembles."""

from __future__ import annotations

import itertools
from typing import Dict, Sequence

import numpy as np
import shap

from src.constants import LABEL_FAKE, LABEL_REAL
from src.models.fusion_model import PlattCalibratedLinearModel, get_feature_slices
from src.models.neural_fusion import NeuralEnsemblePredictor, TextOnlyEnsemblePredictor


DISPLAY_NAMES = {
    "text": "Text",
    "image": "Image",
    "similarity": "Image-Text Similarity",
    "domain": "Domain",
}


class ModalityShapExplainer:
    """Computes exact LinearExplainer Shapley values for v2 Fake (class 0) log-odds."""

    def __init__(
        self,
        model: PlattCalibratedLinearModel,
        feature_order: Sequence[str],
    ) -> None:
        self.model = model
        self.feature_order = list(feature_order)
        self.slices = get_feature_slices(self.feature_order)
        n_features = int(model.classifier.coef_.shape[1])

        if list(model.classes_) != [LABEL_FAKE, LABEL_REAL]:
            raise ValueError(f"Expected classes [0, 1], got {model.classes_}")

        self._explainer = shap.LinearExplainer(
            model.classifier,
            np.zeros((1, n_features), dtype=np.float32),
        )

    def explain_batch(self, features: np.ndarray) -> dict:
        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)

        scaled = self.model.scaler.transform(features)
        raw_shap_real = np.asarray(self._explainer.shap_values(scaled), dtype=np.float64)
        if raw_shap_real.ndim == 1:
            raw_shap_real = raw_shap_real.reshape(1, -1)

        scale = float(self.model.platt_scale)
        shap_fake = -raw_shap_real * scale

        raw_expected_real = float(np.asarray(self._explainer.expected_value).reshape(-1)[0])
        expected_fake = -(raw_expected_real * scale + float(self.model.platt_bias))

        per_sample: list[Dict[str, float]] = []
        for row_idx in range(shap_fake.shape[0]):
            row_contrib: Dict[str, float] = {}
            for block, sl in self.slices.items():
                label = DISPLAY_NAMES[block]
                row_contrib[label] = float(np.sum(shap_fake[row_idx, sl]))
            per_sample.append(row_contrib)

        return {
            "shap_values_fake": shap_fake,
            "expected_value_fake": expected_fake,
            "modality_contributions": per_sample,
        }

    def explain_one(self, features: np.ndarray) -> Dict[str, float]:
        return self.explain_batch(features)["modality_contributions"][0]


class ExactModalityShapley:
    """Computes exact coalition Shapley values over modality groups for v3 neural ensembles.

    Evaluates all 2^M coalitions against the training-mean baseline (16 passes for M=4),
    guaranteeing exact additivity sum(phi_m) + base_logit == fake_logit(x) with zero noise.
    """

    def __init__(self, model: NeuralEnsemblePredictor | TextOnlyEnsemblePredictor, is_multimodal: bool = True) -> None:
        self.model = model
        self.is_multimodal = bool(is_multimodal)
        if self.is_multimodal:
            self.keys = ["text", "nli", "image", "xmodal"]
            self.labels = {
                "text": "Text",
                "nli": "NLI Plausibility",
                "image": "Image",
                "xmodal": "Image-Text Interaction",
            }
        else:
            self.keys = ["text", "nli"]
            self.labels = {
                "text": "Text",
                "nli": "NLI Plausibility",
            }
        self.baselines = {k: np.asarray(model.modality_means[k], dtype=np.float32) for k in self.keys}

    def _fake_logits(self, blocks: Dict[str, np.ndarray]) -> np.ndarray:
        if self.is_multimodal:
            return -self.model.decision_function_blocks(
                blocks["text"], blocks["nli"], blocks["image"], blocks["xmodal"]
            )
        return -self.model.decision_function_blocks(blocks["text"], blocks["nli"])

    def explain_batch(self, blocks: Dict[str, np.ndarray]) -> dict:
        n = len(blocks["text"])
        m = len(self.keys)
        all_masks = list(itertools.product([0, 1], repeat=m))

        # Evaluate all 2^M coalitions vectorized across all N samples
        coalition_vals = np.zeros((len(all_masks), n), dtype=np.float64)
        for c_idx, mask in enumerate(all_masks):
            mixed = {
                k: (blocks[k] if mask[i] == 1 else np.repeat(self.baselines[k], n, axis=0))
                for i, k in enumerate(self.keys)
            }
            coalition_vals[c_idx] = self._fake_logits(mixed)

        mask_to_idx = {mask: i for i, mask in enumerate(all_masks)}
        import math
        m_fact = math.factorial(m)

        phi = np.zeros((n, m), dtype=np.float64)
        for i in range(m):
            others = [j for j in range(m) if j != i]
            for s_tuple in itertools.product([0, 1], repeat=m - 1):
                s_size = sum(s_tuple)
                weight = math.factorial(s_size) * math.factorial(m - s_size - 1) / m_fact
                mask_without = [0] * m
                for pos, j in enumerate(others):
                    mask_without[j] = s_tuple[pos]
                mask_with = list(mask_without)
                mask_with[i] = 1
                diff = coalition_vals[mask_to_idx[tuple(mask_with)]] - coalition_vals[mask_to_idx[tuple(mask_without)]]
                phi[:, i] += weight * diff

        base_expected = float(coalition_vals[mask_to_idx[tuple([0] * m)]][0])
        per_sample = [
            {self.labels[self.keys[j]]: float(phi[row, j]) for j in range(m)}
            for row in range(n)
        ]
        return {
            "shap_values_fake": phi,
            "expected_value_fake": base_expected,
            "modality_contributions": per_sample,
        }

    def explain_one(self, blocks: Dict[str, np.ndarray]) -> Dict[str, float]:
        return self.explain_batch(blocks)["modality_contributions"][0]
