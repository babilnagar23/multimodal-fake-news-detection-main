"""Unified production predictor supporting v3 neural ensemble (default) and v2 bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.constants import MODEL_V3_DIR, MODEL_V3_VERSION
from src.inference.explainability import ExactModalityShapley, ModalityShapExplainer
from src.inference.preprocessing import (
    categorize_domain,
    encode_domain_features,
    normalize_domain,
    validate_and_open_image,
    validate_headline_text,
)
from src.models.fusion_model import (
    assemble_features,
    classify_with_uncertainty,
    get_expected_dim,
    load_model_bundle,
)
from src.models.image_encoder import ClipMultimodalEncoder
from src.models.neural_fusion import compute_cross_modal_features, load_v3_bundle
from src.models.nli_encoder import NliPlausibilityEncoder
from src.models.text_encoder import TextEncoder


@dataclass
class PredictionResult:
    mode: str
    predicted_class: int
    predicted_label: str
    status: str
    display_verdict: str
    prob_fake: float
    prob_real: float
    confidence: float
    cleaned_text: str
    normalized_domain: str
    domain_category: str
    clip_similarity: Optional[float]
    nli_summary: Optional[Dict[str, float]]
    shap_contributions: Optional[Dict[str, float]]
    shap_error: Optional[str]
    model_version: str
    feature_dim: int


class MultimodalNewsPredictor:
    """Loads verified v3 (or v2) artifacts and runs multimodal or text-only screening."""

    def __init__(self, bundle_dir: Path = MODEL_V3_DIR) -> None:
        self.bundle_dir = Path(bundle_dir)
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing required model manifest: {manifest_path}")

        import json
        probe_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_version = str(probe_manifest.get("model_version", ""))

        if self.model_version.startswith("3."):
            self.multimodal_model, self.text_only_model, self.manifest = load_v3_bundle(self.bundle_dir)
            if str(self.manifest.get("model_version")) != MODEL_V3_VERSION:
                raise ValueError(f"Unexpected v3 version: {self.manifest.get('model_version')}")
            self.text_encoder = TextEncoder(
                model_name_or_path=self.manifest["text_model_path"],
                max_length=int(self.manifest["max_text_length"]),
                with_classifier_head=True,
            )
            self.nli_encoder = NliPlausibilityEncoder(
                model_name=self.manifest["nli_model_name"],
                max_length=int(self.manifest["max_text_length"]),
            )
            self.clip_encoder = ClipMultimodalEncoder(
                model_name=self.manifest["clip_model_name"],
                max_text_length=int(self.manifest["clip_max_text_length"]),
            )
            self.mm_explainer = ExactModalityShapley(self.multimodal_model, is_multimodal=True)
            self.text_explainer = ExactModalityShapley(self.text_only_model, is_multimodal=False)
        else:
            self.multimodal_model, self.text_only_model, self.manifest = load_model_bundle(self.bundle_dir)
            self.feature_order: list[str] = list(self.manifest["feature_order"])
            if get_expected_dim(self.feature_order) != int(self.manifest["feature_dim"]):
                raise ValueError("Manifest feature_order dim mismatch.")
            self.text_encoder = TextEncoder(
                model_name_or_path=self.manifest["text_model_path"],
                max_length=int(self.manifest["max_text_length"]),
            )
            self.nli_encoder = None
            self.clip_encoder = ClipMultimodalEncoder(
                model_name=self.manifest["clip_model_name"],
                max_text_length=int(self.manifest["clip_max_text_length"]),
            )
            self.mm_explainer = ModalityShapExplainer(self.multimodal_model, self.feature_order)
            self.text_explainer = ModalityShapExplainer(self.text_only_model, ["text"])

    def predict(
        self,
        headline: object,
        image_source: Optional[object] = None,
        domain: object = "",
    ) -> PredictionResult:
        """Run end-to-end screening prediction with optional image and domain metadata."""
        cleaned_text = validate_headline_text(headline)
        norm_domain = normalize_domain(domain)
        domain_cat = categorize_domain(norm_domain)

        if self.model_version.startswith("3."):
            return self._predict_v3(cleaned_text, image_source, norm_domain, domain_cat)
        return self._predict_v2(cleaned_text, image_source, norm_domain, domain_cat)

    def _predict_v3(
        self,
        cleaned_text: str,
        image_source: Optional[object],
        norm_domain: str,
        domain_cat: str,
    ) -> PredictionResult:
        txt_cls, txt_logits = self.text_encoder.encode_with_logits([cleaned_text], batch_size=1)
        text_feats = np.concatenate([txt_cls, txt_logits], axis=1).astype(np.float32)
        nli_feats = self.nli_encoder.encode([cleaned_text], batch_size=1)
        nli_summary = self.nli_encoder.interpret_scores(nli_feats[0])

        if not np.all(np.isfinite(text_feats)) or not np.all(np.isfinite(nli_feats)):
            raise ValueError("Non-finite text or NLI embeddings produced.")

        if image_source is None:
            probs = self.text_only_model.predict_proba_blocks(text_feats, nli_feats)[0]
            verdict = classify_with_uncertainty(
                prob_fake=float(probs[0]),
                low_thresh=float(self.manifest["uncertain_band"]["low"]),
                high_thresh=float(self.manifest["uncertain_band"]["high"]),
            )
            shap_contrib, shap_err = None, None
            try:
                shap_contrib = self.text_explainer.explain_one({"text": text_feats, "nli": nli_feats})
            except Exception as exc:
                shap_err = str(exc)
            return PredictionResult(
                mode="text_only_fallback",
                predicted_class=verdict["predicted_class"],
                predicted_label=verdict["predicted_label"],
                status=verdict["status"],
                display_verdict=verdict["display_verdict"],
                prob_fake=verdict["prob_fake"],
                prob_real=verdict["prob_real"],
                confidence=verdict["confidence"],
                cleaned_text=cleaned_text,
                normalized_domain=norm_domain,
                domain_category=domain_cat,
                clip_similarity=None,
                nli_summary=nli_summary,
                shap_contributions=shap_contrib,
                shap_error=shap_err,
                model_version=self.model_version,
                feature_dim=int(text_feats.shape[1] + nli_feats.shape[1]),
            )

        rgb_img = validate_and_open_image(image_source)
        img_feats = self.clip_encoder.encode_images([rgb_img], batch_size=1)
        clip_txt_feats = self.clip_encoder.encode_texts([cleaned_text], batch_size=1)
        xmodal_feats = compute_cross_modal_features(img_feats, clip_txt_feats)
        clip_sim = float(xmodal_feats[0, -1])

        probs = self.multimodal_model.predict_proba_blocks(
            text_feats, nli_feats, img_feats, xmodal_feats
        )[0]
        verdict = classify_with_uncertainty(
            prob_fake=float(probs[0]),
            low_thresh=float(self.manifest["uncertain_band"]["low"]),
            high_thresh=float(self.manifest["uncertain_band"]["high"]),
        )
        shap_contrib, shap_err = None, None
        try:
            shap_contrib = self.mm_explainer.explain_one({
                "text": text_feats,
                "nli": nli_feats,
                "image": img_feats,
                "xmodal": xmodal_feats,
            })
        except Exception as exc:
            shap_err = str(exc)

        return PredictionResult(
            mode="multimodal",
            predicted_class=verdict["predicted_class"],
            predicted_label=verdict["predicted_label"],
            status=verdict["status"],
            display_verdict=verdict["display_verdict"],
            prob_fake=verdict["prob_fake"],
            prob_real=verdict["prob_real"],
            confidence=verdict["confidence"],
            cleaned_text=cleaned_text,
            normalized_domain=norm_domain,
            domain_category=domain_cat,
            clip_similarity=clip_sim,
            nli_summary=nli_summary,
            shap_contributions=shap_contrib,
            shap_error=shap_err,
            model_version=self.model_version,
            feature_dim=int(self.manifest["feature_dim"]),
        )

    def _predict_v2(
        self,
        cleaned_text: str,
        image_source: Optional[object],
        norm_domain: str,
        domain_cat: str,
    ) -> PredictionResult:
        text_emb = self.text_encoder.encode([cleaned_text], batch_size=1)
        if image_source is None:
            probs = self.text_only_model.predict_proba(text_emb)[0]
            verdict = classify_with_uncertainty(
                prob_fake=float(probs[0]),
                low_thresh=float(self.manifest["uncertain_band"]["low"]),
                high_thresh=float(self.manifest["uncertain_band"]["high"]),
            )
            shap_contrib, shap_err = None, None
            try:
                shap_contrib = self.text_explainer.explain_one(text_emb)
            except Exception as exc:
                shap_err = str(exc)
            return PredictionResult(
                mode="text_only_fallback",
                predicted_class=verdict["predicted_class"],
                predicted_label=verdict["predicted_label"],
                status=verdict["status"],
                display_verdict=verdict["display_verdict"],
                prob_fake=verdict["prob_fake"],
                prob_real=verdict["prob_real"],
                confidence=verdict["confidence"],
                cleaned_text=cleaned_text,
                normalized_domain=norm_domain,
                domain_category=domain_cat,
                clip_similarity=None,
                nli_summary=None,
                shap_contributions=shap_contrib,
                shap_error=shap_err,
                model_version=self.model_version,
                feature_dim=int(text_emb.shape[1]),
            )

        rgb_img = validate_and_open_image(image_source)
        img_emb = self.clip_encoder.encode_images([rgb_img], batch_size=1)
        clip_txt_emb = self.clip_encoder.encode_texts([cleaned_text], batch_size=1)
        sim_arr = self.clip_encoder.cosine_similarity(img_emb, clip_txt_emb)
        clip_sim = float(sim_arr[0, 0])

        domain_arr = encode_domain_features([norm_domain])[0] if "domain" in self.feature_order else None
        combined = assemble_features(
            feature_order=self.feature_order,
            text_features=text_emb,
            image_features=img_emb,
            similarity_features=sim_arr if "similarity" in self.feature_order else None,
            domain_features=domain_arr,
        )
        probs = self.multimodal_model.predict_proba(combined)[0]
        verdict = classify_with_uncertainty(
            prob_fake=float(probs[0]),
            low_thresh=float(self.manifest["uncertain_band"]["low"]),
            high_thresh=float(self.manifest["uncertain_band"]["high"]),
        )
        shap_contrib, shap_err = None, None
        try:
            shap_contrib = self.mm_explainer.explain_one(combined)
        except Exception as exc:
            shap_err = str(exc)
        return PredictionResult(
            mode="multimodal",
            predicted_class=verdict["predicted_class"],
            predicted_label=verdict["predicted_label"],
            status=verdict["status"],
            display_verdict=verdict["display_verdict"],
            prob_fake=verdict["prob_fake"],
            prob_real=verdict["prob_real"],
            confidence=verdict["confidence"],
            cleaned_text=cleaned_text,
            normalized_domain=norm_domain,
            domain_category=domain_cat,
            clip_similarity=clip_sim,
            nli_summary=None,
            shap_contributions=shap_contrib,
            shap_error=shap_err,
            model_version=self.model_version,
            feature_dim=int(combined.shape[1]),
        )
