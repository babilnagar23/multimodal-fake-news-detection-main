"""Automated tests for v2 model bundle loading, schema checks, probabilities, and SHAP."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from src.constants import LABEL_FAKE, LABEL_REAL, MODEL_V2_DIR, MODEL_V2_VERSION, MODEL_V3_DIR, MODEL_V3_VERSION
from src.inference.explainability import ExactModalityShapley, ModalityShapExplainer
from src.models.fusion_model import load_model_bundle
from src.models.neural_fusion import load_v3_bundle


@pytest.fixture(scope="module")
def loaded_v2():
    if not (MODEL_V2_DIR / "manifest.json").is_file():
        pytest.skip("v2 model bundle not yet trained")
    return load_model_bundle(MODEL_V2_DIR)


def test_v2_bundle_loads_and_matches_manifest(loaded_v2):
    mm_model, txt_model, manifest = loaded_v2
    assert manifest["model_version"] == MODEL_V2_VERSION
    assert manifest["label_mapping"] == {"0": "Fake", "1": "Real"}
    assert list(mm_model.classes_) == [LABEL_FAKE, LABEL_REAL]
    assert list(txt_model.classes_) == [LABEL_FAKE, LABEL_REAL]
    assert mm_model.classifier.coef_.shape[1] == manifest["feature_dim"]


def test_v2_bundle_rejects_mismatched_manifest(tmp_path, loaded_v2):
    shutil.copytree(MODEL_V2_DIR, tmp_path / "bundle")
    mpath = tmp_path / "bundle" / "manifest.json"
    bad = json.loads(mpath.read_text(encoding="utf-8"))
    bad["feature_dim"] = 9999
    mpath.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_bundle(tmp_path / "bundle")


def test_v2_probabilities_and_shap_additivity(loaded_v2):
    mm_model, txt_model, manifest = loaded_v2
    dim = manifest["feature_dim"]
    rng = np.random.default_rng(42)
    X = rng.normal(0, 0.2, size=(5, dim)).astype(np.float32)

    probs = mm_model.predict_proba(X)
    preds = mm_model.predict(X)
    assert probs.shape == (5, 2)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert set(preds.tolist()).issubset({LABEL_FAKE, LABEL_REAL})

    # Text fallback probabilities
    X_txt = rng.normal(0, 0.2, size=(5, 768)).astype(np.float32)
    probs_txt = txt_model.predict_proba(X_txt)
    assert np.allclose(probs_txt.sum(axis=1), 1.0, atol=1e-6)

    # SHAP exact additivity towards Fake (class 0)
    explainer = ModalityShapExplainer(mm_model, manifest["feature_order"])
    res = explainer.explain_batch(X)
    expected_fake_logits = -mm_model.decision_function(X)
    reconstructed = res["shap_values_fake"].sum(axis=1) + res["expected_value_fake"]
    assert np.allclose(reconstructed, expected_fake_logits, atol=1e-4)

    # Single-sample consistency
    one = explainer.explain_one(X[:1])
    assert one == pytest.approx(res["modality_contributions"][0], abs=1e-6)


@pytest.fixture(scope="module")
def loaded_v3():
    if not (MODEL_V3_DIR / "manifest.json").is_file():
        pytest.skip("v3 model bundle not yet trained")
    return load_v3_bundle(MODEL_V3_DIR)


def test_v3_bundle_loads_probabilities_and_exact_shapley(tmp_path, loaded_v3):
    mm_model, txt_model, manifest = loaded_v3
    assert manifest["model_version"] == MODEL_V3_VERSION
    assert manifest["label_mapping"] == {"0": "Fake", "1": "Real"}
    assert manifest["feature_dim"] == 2319
    assert manifest["uses_domain"] is False

    rng = np.random.default_rng(7)
    blocks = {
        "text": rng.normal(0, 0.2, size=(4, 770)).astype(np.float32),
        "nli": rng.normal(0, 0.2, size=(4, 12)).astype(np.float32),
        "image": rng.normal(0, 0.05, size=(4, 512)).astype(np.float32),
        "xmodal": rng.normal(0, 0.05, size=(4, 1025)).astype(np.float32),
    }
    probs = mm_model.predict_proba_blocks(blocks["text"], blocks["nli"], blocks["image"], blocks["xmodal"])
    assert probs.shape == (4, 2)
    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    probs_txt = txt_model.predict_proba_blocks(blocks["text"], blocks["nli"])
    assert probs_txt.shape == (4, 2)
    assert np.allclose(probs_txt.sum(axis=1), 1.0, atol=1e-6)

    # Exact 4-modality Shapley additivity
    explainer = ExactModalityShapley(mm_model, is_multimodal=True)
    shap_res = explainer.explain_batch(blocks)
    expected_fake_logits = -mm_model.decision_function_blocks(
        blocks["text"], blocks["nli"], blocks["image"], blocks["xmodal"]
    )
    reconstructed = shap_res["shap_values_fake"].sum(axis=1) + shap_res["expected_value_fake"]
    assert np.allclose(reconstructed, expected_fake_logits, atol=1e-4)

    # Reject mismatched v3 manifest
    shutil.copytree(MODEL_V3_DIR, tmp_path / "v3_bundle")
    mpath = tmp_path / "v3_bundle" / "manifest.json"
    bad = json.loads(mpath.read_text(encoding="utf-8"))
    bad["model_version"] = "0.0.0"
    mpath.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_v3_bundle(tmp_path / "v3_bundle")
