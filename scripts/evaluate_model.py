"""Evaluate frozen v2 model ONCE on independent test set and compare against legacy v1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.constants import (
    DATA_PROCESSED_DIR,
    FEATURES_DIR,
    LEGACY_MODEL_PATH,
    MODEL_V2_DIR,
    RESULTS_DIR,
)
from src.evaluation.error_analysis import run_error_analysis
from src.evaluation.metrics import compute_classification_metrics
from src.inference.explainability import ModalityShapExplainer
from src.models.fusion_model import assemble_features, load_model_bundle


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mm_model, txt_model, manifest = load_model_bundle(MODEL_V2_DIR)
    feature_order = manifest["feature_order"]
    text_key = "text_finetuned" if manifest["text_model_choice"] == "text_finetuned" else "text_base"

    test_df = pd.read_csv(DATA_PROCESSED_DIR / "multimodal_test.csv")
    test_df["id"] = test_df["id"].astype(str)
    test_ids = np.load(FEATURES_DIR / "test_ids.npy", allow_pickle=True).astype(str)
    if not np.array_equal(test_df["id"].to_numpy(), test_ids):
        raise ValueError("Test CSV and feature IDs are misaligned!")

    y_test = np.load(FEATURES_DIR / "test_labels.npy")
    text_base = np.load(FEATURES_DIR / "test_distilbert_base.npy")
    text_sel = np.load(
        FEATURES_DIR / ("test_distilbert_finetuned.npy" if text_key == "text_finetuned" else "test_distilbert_base.npy")
    )
    img_test = np.load(FEATURES_DIR / "test_clip_image.npy")
    sim_test = np.load(FEATURES_DIR / "test_clip_similarity.npy")
    dom_test = np.load(FEATURES_DIR / "test_domain.npy")

    X_test_v2 = assemble_features(
        feature_order=feature_order,
        text_features=text_sel if "text" in feature_order else None,
        image_features=img_test if "image" in feature_order else None,
        similarity_features=sim_test if "similarity" in feature_order else None,
        domain_features=dom_test if "domain" in feature_order else None,
    )

    probs_v2 = mm_model.predict_proba(X_test_v2)
    metrics_v2 = compute_classification_metrics(y_test, probs_v2)

    probs_txt = txt_model.predict_proba(text_sel)
    metrics_txt = compute_classification_metrics(y_test, probs_txt)

    # Error analysis on independent test set
    error_report = run_error_analysis(test_df, y_test, probs_v2, similarity=sim_test)

    # SHAP validation on test samples (single + batch additivity check)
    explainer = ModalityShapExplainer(mm_model, feature_order)
    shap_batch = explainer.explain_batch(X_test_v2[:50])
    # Verify exact additivity against calibrated Fake log-odds
    raw_logits_real = mm_model.decision_function(X_test_v2[:50])
    expected_logits_fake = -raw_logits_real
    reconstructed = shap_batch["shap_values_fake"].sum(axis=1) + shap_batch["expected_value_fake"]
    max_shap_err = float(np.max(np.abs(reconstructed - expected_logits_fake)))

    mean_abs_by_mod = {}
    for mod in shap_batch["modality_contributions"][0].keys():
        mean_abs_by_mod[mod] = round(
            float(np.mean([abs(row[mod]) for row in shap_batch["modality_contributions"]])), 6
        )

    # Evaluate legacy v1 model on the exact same test records
    legacy_summary = {}
    if LEGACY_MODEL_PATH.is_file():
        legacy_model = joblib.load(LEGACY_MODEL_PATH)
        X_test_v1 = np.concatenate([text_base, img_test, dom_test], axis=1)
        probs_v1_raw = legacy_model.predict_proba(X_test_v1)
        metrics_v1_raw = compute_classification_metrics(y_test, probs_v1_raw)
        # How app.py actually presented legacy v1 outputs to users (inverted 0<->1)
        probs_v1_app_inverted = probs_v1_raw[:, ::-1]
        metrics_v1_app = compute_classification_metrics(y_test, probs_v1_app_inverted)
        legacy_summary = {
            "v1_raw_model_against_fakeddit_labels": metrics_v1_raw,
            "v1_as_displayed_in_buggy_app": metrics_v1_app,
        }

    # Check raw title (with punctuation & casing) vs clean_title on 400 test samples (Phase 5)
    raw_title_check = {}
    if "title" in test_df.columns:
        from src.models.image_encoder import ClipMultimodalEncoder
        from src.models.text_encoder import TextEncoder

        sub_n = min(400, len(test_df))
        sub_df = test_df.iloc[:sub_n]
        raw_titles = sub_df["title"].fillna("").tolist()
        t_enc = TextEncoder(model_name_or_path=manifest["text_model_path"], max_length=int(manifest["max_text_length"]))
        c_enc = ClipMultimodalEncoder(model_name=manifest["clip_model_name"], max_text_length=int(manifest["clip_max_text_length"]))
        raw_t_emb = t_enc.encode(raw_titles, batch_size=64)
        raw_c_txt = c_enc.encode_texts(raw_titles, batch_size=64)
        raw_sim = c_enc.cosine_similarity(img_test[:sub_n], raw_c_txt)
        X_raw_title = assemble_features(
            feature_order=feature_order,
            text_features=raw_t_emb if "text" in feature_order else None,
            image_features=img_test[:sub_n] if "image" in feature_order else None,
            similarity_features=raw_sim if "similarity" in feature_order else None,
            domain_features=dom_test[:sub_n] if "domain" in feature_order else None,
        )
        m_clean_sub = compute_classification_metrics(y_test[:sub_n], probs_v2[:sub_n])
        m_raw_sub = compute_classification_metrics(y_test[:sub_n], mm_model.predict_proba(X_raw_title))
        raw_title_check = {
            "samples": sub_n,
            "clean_title_accuracy": round(m_clean_sub["accuracy"], 4),
            "clean_title_macro_f1": round(m_clean_sub["macro_f1"], 4),
            "raw_title_accuracy": round(m_raw_sub["accuracy"], 4),
            "raw_title_macro_f1": round(m_raw_sub["macro_f1"], 4),
        }

    # Update manifest with frozen test metrics
    manifest["test_metrics"] = metrics_v2
    manifest["text_fallback_test_metrics"] = metrics_txt
    (MODEL_V2_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    eval_out = {
        "v2_multimodal_test_metrics": metrics_v2,
        "v2_text_fallback_test_metrics": metrics_txt,
        "legacy_v1_comparison": legacy_summary,
        "raw_title_vs_clean_title": raw_title_check,
        "error_analysis": error_report,
        "shap_validation": {
            "samples_checked": 50,
            "max_additivity_error_logits": max_shap_err,
            "mean_abs_modality_contribution": mean_abs_by_mod,
        },
    }
    (RESULTS_DIR / "final_evaluation_results.json").write_text(
        json.dumps(eval_out, indent=2), encoding="utf-8"
    )

    # Save clean comparison CSV
    rows = [
        {
            "Model": "v1_Legacy (as displayed in buggy app.py)",
            "Accuracy": round(legacy_summary["v1_as_displayed_in_buggy_app"]["accuracy"], 4),
            "Macro_F1": round(legacy_summary["v1_as_displayed_in_buggy_app"]["macro_f1"], 4),
            "ROC_AUC": round(legacy_summary["v1_as_displayed_in_buggy_app"]["roc_auc"], 4),
            "Brier": round(legacy_summary["v1_as_displayed_in_buggy_app"]["brier_score"], 4),
        },
        {
            "Model": "v1_Legacy (raw Fakeddit labels)",
            "Accuracy": round(legacy_summary["v1_raw_model_against_fakeddit_labels"]["accuracy"], 4),
            "Macro_F1": round(legacy_summary["v1_raw_model_against_fakeddit_labels"]["macro_f1"], 4),
            "ROC_AUC": round(legacy_summary["v1_raw_model_against_fakeddit_labels"]["roc_auc"], 4),
            "Brier": round(legacy_summary["v1_raw_model_against_fakeddit_labels"]["brier_score"], 4),
        },
        {
            "Model": "v2_Text_Only_Fallback",
            "Accuracy": round(metrics_txt["accuracy"], 4),
            "Macro_F1": round(metrics_txt["macro_f1"], 4),
            "ROC_AUC": round(metrics_txt["roc_auc"], 4),
            "Brier": round(metrics_txt["brier_score"], 4),
        },
        {
            "Model": f"v2_Production ({manifest['selected_configuration']})",
            "Accuracy": round(metrics_v2["accuracy"], 4),
            "Macro_F1": round(metrics_v2["macro_f1"], 4),
            "ROC_AUC": round(metrics_v2["roc_auc"], 4),
            "Brier": round(metrics_v2["brier_score"], 4),
        },
    ]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    print("Independent Test Evaluation Complete:")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"SHAP max additivity error: {max_shap_err:.2e}")


if __name__ == "__main__":
    main()
