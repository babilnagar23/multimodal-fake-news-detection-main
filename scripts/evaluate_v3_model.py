"""Evaluate frozen v3 bundle on Fakeddit test, External News test, and real-world claims."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.constants import DATA_PROCESSED_DIR, FEATURES_DIR, MODEL_V3_DIR, RESULTS_DIR
from src.evaluation.error_analysis import run_error_analysis
from src.evaluation.metrics import compute_classification_metrics
from src.inference.explainability import ExactModalityShapley
from src.models.neural_fusion import compute_cross_modal_features, load_v3_bundle


def _load_test_blocks(use_raw_title: bool = False):
    df = pd.read_csv(DATA_PROCESSED_DIR / "multimodal_test.csv")
    suf = "_rawtitle" if use_raw_title else ""
    txt_cls = np.load(FEATURES_DIR / f"test_roberta{suf}_cls.npy")
    txt_log = np.load(FEATURES_DIR / f"test_roberta{suf}_logits.npy")
    nli = np.load(FEATURES_DIR / f"test_nli{suf}.npy")
    img = np.load(FEATURES_DIR / "test_clip_image.npy")
    clip_txt = np.load(FEATURES_DIR / "test_clip_text.npy")
    xmodal = compute_cross_modal_features(img, clip_txt)
    y = np.load(FEATURES_DIR / "test_labels.npy")
    return df, {
        "text": np.concatenate([txt_cls, txt_log], axis=1).astype(np.float32),
        "nli": nli.astype(np.float32),
        "image": img.astype(np.float32),
        "xmodal": xmodal.astype(np.float32),
    }, y


def main() -> None:
    mm_model, txt_model, manifest = load_v3_bundle(MODEL_V3_DIR)

    # 1. Fakeddit independent test (clean_title & raw title)
    te_df, te_blocks, y_te = _load_test_blocks(use_raw_title=False)
    _, te_raw_blocks, _ = _load_test_blocks(use_raw_title=True)

    probs_te = mm_model.predict_proba_blocks(te_blocks["text"], te_blocks["nli"], te_blocks["image"], te_blocks["xmodal"])
    probs_te_raw = mm_model.predict_proba_blocks(te_raw_blocks["text"], te_raw_blocks["nli"], te_raw_blocks["image"], te_raw_blocks["xmodal"])
    probs_te_txt = txt_model.predict_proba_blocks(te_blocks["text"], te_blocks["nli"])

    m_te = compute_classification_metrics(y_te, probs_te)
    m_te_raw = compute_classification_metrics(y_te, probs_te_raw)
    m_te_txt = compute_classification_metrics(y_te, probs_te_txt)

    # 2. External Real-World News independent test (overall & per-source + multimodal-padded)
    ext_te_text = np.concatenate([
        np.load(FEATURES_DIR / "ext_test_roberta_cls.npy"),
        np.load(FEATURES_DIR / "ext_test_roberta_logits.npy"),
    ], axis=1).astype(np.float32)
    ext_te_nli = np.load(FEATURES_DIR / "ext_test_nli.npy").astype(np.float32)
    ext_te_y = np.load(FEATURES_DIR / "ext_test_labels.npy")
    probs_ext_txt = txt_model.predict_proba_blocks(ext_te_text, ext_te_nli)
    m_ext_txt = compute_classification_metrics(ext_te_y, probs_ext_txt)

    ext_te_img_pad = np.repeat(mm_model.modality_means["image"].reshape(1, -1), len(ext_te_y), axis=0)
    ext_te_xm_pad = np.repeat(mm_model.modality_means["xmodal"].reshape(1, -1), len(ext_te_y), axis=0)
    probs_ext_mm = mm_model.predict_proba_blocks(ext_te_text, ext_te_nli, ext_te_img_pad, ext_te_xm_pad)
    m_ext_mm = compute_classification_metrics(ext_te_y, probs_ext_mm)

    ext_per_source = {}
    ext_df_path = DATA_PROCESSED_DIR / "external_news_test_sample.csv"
    if ext_df_path.is_file():
        ext_te_df = pd.read_csv(ext_df_path)
        if len(ext_te_df) == len(ext_te_y) and "source" in ext_te_df.columns:
            for src, grp in ext_te_df.groupby("source"):
                idx = grp.index.to_numpy()
                ext_per_source[str(src)] = {
                    "count": int(len(idx)),
                    "text_fallback": compute_classification_metrics(ext_te_y[idx], probs_ext_txt[idx]),
                    "multimodal_padded": compute_classification_metrics(ext_te_y[idx], probs_ext_mm[idx]),
                }

    # 3. Error analysis & exact Shapley verification
    sim_arr = te_blocks["xmodal"][:, -1:]
    err_report = run_error_analysis(te_df, y_te, probs_te, similarity=sim_arr)

    explainer = ExactModalityShapley(mm_model, is_multimodal=True)
    sub_blocks = {k: v[:50] for k, v in te_blocks.items()}
    shap_res = explainer.explain_batch(sub_blocks)
    expected_fake_logits = -mm_model.decision_function_blocks(
        sub_blocks["text"], sub_blocks["nli"], sub_blocks["image"], sub_blocks["xmodal"]
    )
    reconstructed = shap_res["shap_values_fake"].sum(axis=1) + shap_res["expected_value_fake"]
    max_shap_err = float(np.max(np.abs(reconstructed - expected_fake_logits)))

    manifest["test_metrics"] = m_te
    manifest["test_metrics_rawtitle"] = m_te_raw
    manifest["text_fallback_test_metrics_fakeddit"] = m_te_txt
    manifest["text_fallback_test_metrics_external_news"] = m_ext_txt
    (MODEL_V3_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    out = {
        "v3_fakeddit_test_clean": m_te,
        "v3_fakeddit_test_rawtitle": m_te_raw,
        "v3_fakeddit_text_fallback_test": m_te_txt,
        "v3_external_news_text_test": m_ext_txt,
        "v3_external_news_multimodal_padded_test": m_ext_mm,
        "v3_external_news_per_source": ext_per_source,
        "error_analysis": err_report,
        "shap_validation": {
            "samples_checked": 50,
            "max_additivity_error_logits": max_shap_err,
            "mean_abs_modality_contribution": {
                k: round(float(np.mean([abs(r[k]) for r in shap_res["modality_contributions"]])), 4)
                for k in shap_res["modality_contributions"][0].keys()
            },
        },
    }
    (RESULTS_DIR / "v3_final_evaluation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== V3 INDEPENDENT TEST SUMMARY ===")
    print(f"Fakeddit Multimodal (clean_title): acc={m_te['accuracy']:.4f}, macro_f1={m_te['macro_f1']:.4f}, auc={m_te['roc_auc']:.4f}, brier={m_te['brier_score']:.4f}, ece={m_te['ece']:.4f}")
    print(f"Fakeddit Multimodal (raw title):   acc={m_te_raw['accuracy']:.4f}, macro_f1={m_te_raw['macro_f1']:.4f}, auc={m_te_raw['roc_auc']:.4f}")
    print(f"Fakeddit Text-Only Fallback:       acc={m_te_txt['accuracy']:.4f}, macro_f1={m_te_txt['macro_f1']:.4f}, auc={m_te_txt['roc_auc']:.4f}")
    print(f"External News Test (text-only):    acc={m_ext_txt['accuracy']:.4f}, macro_f1={m_ext_txt['macro_f1']:.4f}, auc={m_ext_txt['roc_auc']:.4f}")
    print(f"External News Test (mm-padded):    acc={m_ext_mm['accuracy']:.4f}, macro_f1={m_ext_mm['macro_f1']:.4f}, auc={m_ext_mm['roc_auc']:.4f}")
    for src, smet in ext_per_source.items():
        print(f"  External [{src}] (n={smet['count']}): txt_acc={smet['text_fallback']['accuracy']:.4f}, mm_acc={smet['multimodal_padded']['accuracy']:.4f}")
    print(f"Exact Modality Shapley max err:    {max_shap_err:.2e}")


if __name__ == "__main__":
    main()
