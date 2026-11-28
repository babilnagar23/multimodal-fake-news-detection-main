"""Train v3 Gated Multimodal Neural Ensemble + Text-Only Fallback, calibrate, and save bundle."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import PIL
import shap
import sklearn
import streamlit
import torch
import transformers
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.constants import (
    CLIP_MAX_TEXT_LENGTH,
    CLIP_MODEL_NAME,
    DATA_PROCESSED_DIR,
    FEATURES_DIR,
    LABEL_MAPPING,
    MAX_TEXT_LENGTH,
    MODEL_V3_DIR,
    MODEL_V3_VERSION,
    NLI_MODEL_NAME,
    NEWS_SUBREDDITS,
    RANDOM_SEED,
    RESULTS_DIR,
    ROBERTA_FINETUNED_DIR,
    UNCERTAIN_FAKE_PROB_HIGH,
    UNCERTAIN_FAKE_PROB_LOW,
)
from src.evaluation.metrics import compute_classification_metrics
from src.models.neural_fusion import (
    NeuralEnsemblePredictor,
    TextOnlyEnsemblePredictor,
    compute_cross_modal_features,
    save_v3_bundle,
    train_gated_multimodal_net,
    train_text_only_neural_net,
)


def _load_fakeddit_v3(split: str, use_raw_title: bool = False) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df = pd.read_csv(DATA_PROCESSED_DIR / f"multimodal_{split}.csv")
    df["id"] = df["id"].astype(str)
    ids = np.load(FEATURES_DIR / f"{split}_ids.npy", allow_pickle=True).astype(str)
    if not np.array_equal(df["id"].to_numpy(), ids):
        raise ValueError(f"ID misalignment in {split}")

    suf = "_rawtitle" if use_raw_title and (FEATURES_DIR / f"{split}_roberta_rawtitle_cls.npy").is_file() else ""
    txt_cls = np.load(FEATURES_DIR / f"{split}_roberta{suf}_cls.npy")
    txt_log = np.load(FEATURES_DIR / f"{split}_roberta{suf}_logits.npy")
    nli = np.load(FEATURES_DIR / f"{split}_nli{'_rawtitle' if suf else ''}.npy")
    img = np.load(FEATURES_DIR / f"{split}_clip_image.npy")
    clip_txt = np.load(FEATURES_DIR / f"{split}_clip_text.npy")
    xmodal = compute_cross_modal_features(img, clip_txt)
    labels = np.load(FEATURES_DIR / f"{split}_labels.npy")

    return df, {
        "text": np.concatenate([txt_cls, txt_log], axis=1).astype(np.float32),
        "nli": nli.astype(np.float32),
        "image": img.astype(np.float32),
        "xmodal": xmodal.astype(np.float32),
        "labels": labels,
    }


def _load_external_v3(split: str) -> tuple[pd.DataFrame | None, dict[str, np.ndarray]]:
    sample_path = DATA_PROCESSED_DIR / f"external_news_{split}_sample.csv"
    edf = pd.read_csv(sample_path) if sample_path.is_file() else None
    txt_cls = np.load(FEATURES_DIR / f"ext_{split}_roberta_cls.npy")
    txt_log = np.load(FEATURES_DIR / f"ext_{split}_roberta_logits.npy")
    nli = np.load(FEATURES_DIR / f"ext_{split}_nli.npy")
    labels = np.load(FEATURES_DIR / f"ext_{split}_labels.npy")
    if edf is not None and len(edf) != len(labels):
        edf = None
    return edf, {
        "text": np.concatenate([txt_cls, txt_log], axis=1).astype(np.float32),
        "nli": nli.astype(np.float32),
        "labels": labels,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tr_df, tr = _load_fakeddit_v3("train")
    va_df, va = _load_fakeddit_v3("validation")
    va_raw_df, va_raw = _load_fakeddit_v3("validation", use_raw_title=True)
    ext_tr_df, ext_tr = _load_external_v3("train")
    ext_va_df, ext_va = _load_external_v3("validation")

    # Deterministic stratified split of Fakeddit validation into selection (50%) and calibration (50%)
    strata = va_df["2_way_label"].astype(str) + "_" + va_df["subreddit"].astype(str)
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts) >= 5, va_df["2_way_label"].astype(str) + "_other")
    if (strata.value_counts() < 2).any():
        strata = va_df["2_way_label"].astype(str)
    sel_idx, cal_idx = train_test_split(
        np.arange(len(va_df)),
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=strata,
    )

    # Subreddit-rebalanced weights for multimodal training so news/satire subreddits get fair importance
    sub_counts = tr_df["subreddit"].value_counts()
    weights_fk = np.array([
        1.5 if s in NEWS_SUBREDDITS else min(1.2, (500.0 / max(sub_counts[s], 1)) ** 0.25)
        for s in tr_df["subreddit"]
    ], dtype=np.float32)
    weights_fk = weights_fk / weights_fk.mean()

    # Mix external news headlines paired with Fakeddit training image mean baseline (weight 0.65)
    # so the multimodal classifier stays accurate on real-world news even with neutral/arbitrary photos
    img_mean = tr["image"].mean(axis=0, keepdims=True).astype(np.float32)
    xmodal_mean = tr["xmodal"].mean(axis=0, keepdims=True).astype(np.float32)
    n_ext = len(ext_tr["labels"])

    rng = np.random.default_rng(RANDOM_SEED)
    # Add tiny zero-mean noise to baseline image slots for external text records so std isn't collapsed
    ext_img_pad = np.repeat(img_mean, n_ext, axis=0)
    ext_xm_pad = np.repeat(xmodal_mean, n_ext, axis=0)

    tr_mix = {
        "text": np.concatenate([tr["text"], ext_tr["text"]], axis=0),
        "nli": np.concatenate([tr["nli"], ext_tr["nli"]], axis=0),
        "image": np.concatenate([tr["image"], ext_img_pad], axis=0),
        "xmodal": np.concatenate([tr["xmodal"], ext_xm_pad], axis=0),
    }
    y_tr_mix = np.concatenate([tr["labels"], ext_tr["labels"]], axis=0)
    w_tr_mix = np.concatenate([weights_fk, np.full(n_ext, 0.65, dtype=np.float32)], axis=0)

    # Deterministic 50/50 stratified split of external validation into selection and calibration
    n_ext_va = len(ext_va["labels"])
    if ext_va_df is not None and "source" in ext_va_df.columns:
        ext_strata = ext_va_df["source"].astype(str) + "_" + ext_va_df["2_way_label"].astype(str)
    else:
        ext_strata = ext_va["labels"].astype(str)
    ext_sel_idx, ext_cal_idx = train_test_split(
        np.arange(n_ext_va),
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=ext_strata,
    )

    ext_va_sel_img = np.repeat(img_mean, len(ext_sel_idx), axis=0)
    ext_va_sel_xm = np.repeat(xmodal_mean, len(ext_sel_idx), axis=0)

    # Validation slice for neural early stopping (Fakeddit val_select clean + ext_sel)
    va_sel_blocks = {
        "text": np.concatenate([va["text"][sel_idx], ext_va["text"][ext_sel_idx]], axis=0),
        "nli": np.concatenate([va["nli"][sel_idx], ext_va["nli"][ext_sel_idx]], axis=0),
        "image": np.concatenate([va["image"][sel_idx], ext_va_sel_img], axis=0),
        "xmodal": np.concatenate([va["xmodal"][sel_idx], ext_va_sel_xm], axis=0),
    }
    y_va_sel = np.concatenate([va["labels"][sel_idx], ext_va["labels"][ext_sel_idx]], axis=0)
    va_sel_fk_only = {k: va[k][sel_idx] for k in ("text", "nli", "image", "xmodal")}
    y_va_sel_fk = va["labels"][sel_idx]

    print("Training v3 GatedMultimodalNet...")
    neural_state, scalers, means, nn_hist = train_gated_multimodal_net(
        tr_blocks=tr_mix,
        y_train=y_tr_mix,
        va_blocks=va_sel_blocks,
        y_val=y_va_sel,
        sample_weights=w_tr_mix,
        epochs=24,
        batch_size=128,
        lr=5e-4,
        weight_decay=1e-2,
        seed=RANDOM_SEED,
    )

    print("Training v3 regularized Linear skip model...")
    X_tr_lin_raw = np.concatenate([tr_mix["text"], tr_mix["nli"], tr_mix["image"], tr_mix["xmodal"]], axis=1)
    lin_scaler = StandardScaler().fit(X_tr_lin_raw)
    X_tr_lin = lin_scaler.transform(X_tr_lin_raw)

    best_c, best_lin, best_lin_f1 = 0.005, None, -1.0
    X_va_sel_lin = lin_scaler.transform(
        np.concatenate([va_sel_blocks["text"], va_sel_blocks["nli"], va_sel_blocks["image"], va_sel_blocks["xmodal"]], axis=1)
    )
    for c_val in [0.0005, 0.001, 0.005, 0.01, 0.05]:
        lr = LogisticRegression(C=c_val, max_iter=2000, random_state=RANDOM_SEED)
        lr.fit(X_tr_lin, y_tr_mix, sample_weight=w_tr_mix)
        probs = lr.predict_proba(X_va_sel_lin)
        met = compute_classification_metrics(y_va_sel, probs)
        if met["macro_f1"] > best_lin_f1:
            best_lin_f1 = met["macro_f1"]
            best_c = c_val
            best_lin = lr

    # Record standalone neural vs linear ablation on Fakeddit val_select
    nn_only_pred = NeuralEnsemblePredictor(
        scalers=scalers, neural_state_dict=neural_state, linear_model=best_lin, linear_scaler=lin_scaler,
        blend_alpha=1.0, modality_means=means,
    )
    lin_only_pred = NeuralEnsemblePredictor(
        scalers=scalers, neural_state_dict=neural_state, linear_model=best_lin, linear_scaler=lin_scaler,
        blend_alpha=0.0, modality_means=means,
    )
    ablation_sel = {
        "linear_only_val_select_combined": compute_classification_metrics(
            y_va_sel, lin_only_pred.predict_proba_blocks(va_sel_blocks["text"], va_sel_blocks["nli"], va_sel_blocks["image"], va_sel_blocks["xmodal"])
        ),
        "neural_only_val_select_combined": compute_classification_metrics(
            y_va_sel, nn_only_pred.predict_proba_blocks(va_sel_blocks["text"], va_sel_blocks["nli"], va_sel_blocks["image"], va_sel_blocks["xmodal"])
        ),
        "linear_only_val_select_fakeddit": compute_classification_metrics(
            y_va_sel_fk, lin_only_pred.predict_proba_blocks(va_sel_fk_only["text"], va_sel_fk_only["nli"], va_sel_fk_only["image"], va_sel_fk_only["xmodal"])
        ),
        "neural_only_val_select_fakeddit": compute_classification_metrics(
            y_va_sel_fk, nn_only_pred.predict_proba_blocks(va_sel_fk_only["text"], va_sel_fk_only["nli"], va_sel_fk_only["image"], va_sel_fk_only["xmodal"])
        ),
    }

    # Tune blend_alpha jointly on combined val_select (Fakeddit + External)
    best_alpha, best_blend_score = 0.75, -1.0
    for alpha in [0.5, 0.65, 0.75, 0.85, 1.0]:
        cand = NeuralEnsemblePredictor(
            scalers=scalers,
            neural_state_dict=neural_state,
            linear_model=best_lin,
            linear_scaler=lin_scaler,
            blend_alpha=alpha,
            modality_means=means,
        )
        probs = cand.predict_proba_blocks(
            va_sel_blocks["text"], va_sel_blocks["nli"], va_sel_blocks["image"], va_sel_blocks["xmodal"]
        )
        met = compute_classification_metrics(y_va_sel, probs)
        if met["macro_f1"] > best_blend_score:
            best_blend_score = met["macro_f1"]
            best_alpha = alpha

    raw_mm = NeuralEnsemblePredictor(
        scalers=scalers,
        neural_state_dict=neural_state,
        linear_model=best_lin,
        linear_scaler=lin_scaler,
        blend_alpha=best_alpha,
        modality_means=means,
    )

    # Calibrate on val_cal + ext_cal (never test!)
    ext_va_cal_img = np.repeat(img_mean, len(ext_cal_idx), axis=0)
    ext_va_cal_xm = np.repeat(xmodal_mean, len(ext_cal_idx), axis=0)
    va_cal_blocks = {
        "text": np.concatenate([va["text"][cal_idx], ext_va["text"][ext_cal_idx]], axis=0),
        "nli": np.concatenate([va["nli"][cal_idx], ext_va["nli"][ext_cal_idx]], axis=0),
        "image": np.concatenate([va["image"][cal_idx], ext_va_cal_img], axis=0),
        "xmodal": np.concatenate([va["xmodal"][cal_idx], ext_va_cal_xm], axis=0),
    }
    y_va_cal = np.concatenate([va["labels"][cal_idx], ext_va["labels"][ext_cal_idx]], axis=0)
    uncal_met = compute_classification_metrics(
        y_va_cal,
        raw_mm.predict_proba_blocks(va_cal_blocks["text"], va_cal_blocks["nli"], va_cal_blocks["image"], va_cal_blocks["xmodal"]),
    )
    cal_mm = NeuralEnsemblePredictor(
        scalers=scalers,
        neural_state_dict=neural_state,
        linear_model=best_lin,
        linear_scaler=lin_scaler,
        blend_alpha=best_alpha,
        modality_means=means,
    ).fit_platt(va_cal_blocks["text"], va_cal_blocks["nli"], va_cal_blocks["image"], va_cal_blocks["xmodal"], y_va_cal)

    # Check 5-fold OOF Platt improvement on combined val_cal + ext_cal
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_probs = np.zeros((len(y_va_cal), 2), dtype=float)
    for f_tr, f_te in skf.split(va_cal_blocks["text"], y_va_cal):
        tmp = NeuralEnsemblePredictor(
            scalers=scalers, neural_state_dict=neural_state, linear_model=best_lin, linear_scaler=lin_scaler,
            blend_alpha=best_alpha, modality_means=means
        ).fit_platt(
            va_cal_blocks["text"][f_tr], va_cal_blocks["nli"][f_tr], va_cal_blocks["image"][f_tr], va_cal_blocks["xmodal"][f_tr], y_va_cal[f_tr]
        )
        oof_probs[f_te] = tmp.predict_proba_blocks(
            va_cal_blocks["text"][f_te], va_cal_blocks["nli"][f_te], va_cal_blocks["image"][f_te], va_cal_blocks["xmodal"][f_te]
        )
    cal_oof_met = compute_classification_metrics(y_va_cal, oof_probs)
    final_mm = cal_mm if cal_oof_met["brier_score"] < uncal_met["brier_score"] else raw_mm

    # Train Text-Only Fallback Ensemble on Fakeddit + External news headlines
    print("Training v3 Text-Only Fallback Ensemble...")
    y_va_cal_fk = va["labels"][cal_idx]
    txt_tr_text = np.concatenate([tr["text"], ext_tr["text"]], axis=0)
    txt_tr_nli = np.concatenate([tr["nli"], ext_tr["nli"]], axis=0)
    txt_tr_y = y_tr_mix
    txt_va_text = np.concatenate([va["text"][sel_idx], ext_va["text"][ext_sel_idx]], axis=0)
    txt_va_nli = np.concatenate([va["nli"][sel_idx], ext_va["nli"][ext_sel_idx]], axis=0)
    txt_va_y = np.concatenate([y_va_sel_fk, ext_va["labels"][ext_sel_idx]], axis=0)

    txt_state, txt_scalers, txt_means = train_text_only_neural_net(
        tr_text=txt_tr_text,
        tr_nli=txt_tr_nli,
        y_train=txt_tr_y,
        va_text=txt_va_text,
        va_nli=txt_va_nli,
        y_val=txt_va_y,
        sample_weights=np.concatenate([weights_fk, np.ones(n_ext, dtype=np.float32)]),
        epochs=20,
        seed=RANDOM_SEED,
    )
    txt_lin_scaler = StandardScaler().fit(np.concatenate([txt_tr_text, txt_tr_nli], axis=1))
    txt_lin = LogisticRegression(C=0.01, max_iter=2000, random_state=RANDOM_SEED)
    txt_lin.fit(
        txt_lin_scaler.transform(np.concatenate([txt_tr_text, txt_tr_nli], axis=1)),
        txt_tr_y,
        sample_weight=np.concatenate([weights_fk, np.ones(n_ext, dtype=np.float32)]),
    )
    txt_cal_text = np.concatenate([va["text"][cal_idx], ext_va["text"][ext_cal_idx]], axis=0)
    txt_cal_nli = np.concatenate([va["nli"][cal_idx], ext_va["nli"][ext_cal_idx]], axis=0)
    txt_cal_y = np.concatenate([y_va_cal_fk, ext_va["labels"][ext_cal_idx]], axis=0)
    final_txt = TextOnlyEnsemblePredictor(
        scalers=txt_scalers,
        neural_state_dict=txt_state,
        linear_model=txt_lin,
        linear_scaler=txt_lin_scaler,
        blend_alpha=0.70,
        modality_means=txt_means,
    ).fit_platt(txt_cal_text, txt_cal_nli, txt_cal_y)

    # Validation metrics
    val_fk_met = compute_classification_metrics(
        va["labels"],
        final_mm.predict_proba_blocks(va["text"], va["nli"], va["image"], va["xmodal"]),
    )
    val_fk_raw_met = compute_classification_metrics(
        va_raw["labels"],
        final_mm.predict_proba_blocks(va_raw["text"], va_raw["nli"], va_raw["image"], va_raw["xmodal"]),
    )
    val_txt_ext_met = compute_classification_metrics(
        ext_va["labels"],
        final_txt.predict_proba_blocks(ext_va["text"], ext_va["nli"]),
    )
    val_mm_ext_met = compute_classification_metrics(
        ext_va["labels"],
        final_mm.predict_proba_blocks(
            ext_va["text"],
            ext_va["nli"],
            np.repeat(img_mean, n_ext_va, axis=0),
            np.repeat(xmodal_mean, n_ext_va, axis=0),
        ),
    )
    val_txt_fk_met = compute_classification_metrics(
        va["labels"],
        final_txt.predict_proba_blocks(va["text"], va["nli"]),
    )

    manifest = {
        "model_version": MODEL_V3_VERSION,
        "selected_configuration": "V3 GatedMultimodalNet + Linear Ensemble (RoBERTa-base + NLI-DeBERTa + CLIP + Cross-Modal)",
        "label_mapping": {str(k): v for k, v in LABEL_MAPPING.items()},
        "text_model_choice": "roberta_finetuned",
        "text_model_path": str(ROBERTA_FINETUNED_DIR),
        "nli_model_name": NLI_MODEL_NAME,
        "clip_model_name": CLIP_MODEL_NAME,
        "max_text_length": MAX_TEXT_LENGTH,
        "clip_max_text_length": CLIP_MAX_TEXT_LENGTH,
        "image_preprocessing": {
            "color_mode": "RGB",
            "alpha_composite_bg": [255, 255, 255],
            "processor": CLIP_MODEL_NAME,
        },
        "feature_order": ["text", "nli", "image", "xmodal"],
        "feature_dim": 2319,
        "uses_domain": False,
        "uses_similarity": True,
        "classifier_config": {
            "type": "NeuralEnsemblePredictor(GatedMultimodalNet + LogisticRegression)",
            "linear_C": best_c,
            "blend_alpha": best_alpha,
            "platt_scale": final_mm.platt_scale,
            "platt_bias": final_mm.platt_bias,
        },
        "uncertain_band": {
            "low": UNCERTAIN_FAKE_PROB_LOW,
            "high": UNCERTAIN_FAKE_PROB_HIGH,
        },
        "package_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "streamlit": streamlit.__version__,
            "joblib": joblib.__version__,
            "pillow": PIL.__version__,
        },
        "validation_metrics_fakeddit_clean": val_fk_met,
        "validation_metrics_fakeddit_rawtitle": val_fk_raw_met,
        "validation_metrics_text_fallback_fakeddit": val_txt_fk_met,
        "validation_metrics_text_fallback_external_news": val_txt_ext_met,
        "test_metrics": None,
    }

    save_v3_bundle(MODEL_V3_DIR, final_mm, final_txt, manifest)
    (RESULTS_DIR / "v3_validation_experiments.json").write_text(
        json.dumps({
            "nn_history": nn_hist,
            "best_linear_C": best_c,
            "best_blend_alpha": best_alpha,
            "platt_calibration": {
                "uncalibrated_val_cal_brier": round(uncal_met["brier_score"], 4),
                "uncalibrated_val_cal_ece": round(uncal_met["ece"], 4),
                "calibrated_oof_val_cal_brier": round(cal_oof_met["brier_score"], 4),
                "calibrated_oof_val_cal_ece": round(cal_oof_met["ece"], 4),
            },
            "ablation_val_select": ablation_sel,
            "val_fakeddit_clean": val_fk_met,
            "val_fakeddit_rawtitle": val_fk_raw_met,
            "val_multimodal_external_news": val_mm_ext_met,
            "val_text_fallback_external_news": val_txt_ext_met,
        }, indent=2),
        encoding="utf-8",
    )

    print("Saved v3 bundle to", MODEL_V3_DIR)
    print(f"Fakeddit Val (clean_title): acc={val_fk_met['accuracy']:.4f}, macro_f1={val_fk_met['macro_f1']:.4f}, auc={val_fk_met['roc_auc']:.4f}, ece={val_fk_met['ece']:.4f}")
    print(f"Fakeddit Val (raw title):   acc={val_fk_raw_met['accuracy']:.4f}, macro_f1={val_fk_raw_met['macro_f1']:.4f}")
    print(f"External News Val (text):   acc={val_txt_ext_met['accuracy']:.4f}, macro_f1={val_txt_ext_met['macro_f1']:.4f}, auc={val_txt_ext_met['roc_auc']:.4f}")
    print(f"External News Val (mm-pad): acc={val_mm_ext_met['accuracy']:.4f}, macro_f1={val_mm_ext_met['macro_f1']:.4f}, auc={val_mm_ext_met['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
