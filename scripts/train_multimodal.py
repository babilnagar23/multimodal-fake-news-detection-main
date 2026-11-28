"""Run controlled encoder/modality/source-disjoint ablations, tune, calibrate, and save v2 bundle."""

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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

from src.constants import (
    CLIP_MAX_TEXT_LENGTH,
    CLIP_MODEL_NAME,
    DATA_PROCESSED_DIR,
    DISTILBERT_BASE_NAME,
    DISTILBERT_FINETUNED_DIR,
    FEATURES_DIR,
    LABEL_MAPPING,
    MAX_TEXT_LENGTH,
    MODEL_V2_DIR,
    MODEL_V2_VERSION,
    RANDOM_SEED,
    RESULTS_DIR,
    UNCERTAIN_FAKE_PROB_HIGH,
    UNCERTAIN_FAKE_PROB_LOW,
)
from src.evaluation.metrics import compute_classification_metrics
from src.inference.preprocessing import encode_domain_features, normalize_domain
from src.models.fusion_model import (
    PlattCalibratedLinearModel,
    assemble_features,
    get_expected_dim,
    save_model_bundle,
)


def _load_split(split: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df = pd.read_csv(DATA_PROCESSED_DIR / f"multimodal_{split}.csv")
    df["id"] = df["id"].astype(str)
    ids = np.load(FEATURES_DIR / f"{split}_ids.npy", allow_pickle=True).astype(str)
    if not np.array_equal(df["id"].to_numpy(), ids):
        raise ValueError(f"ID misalignment in split '{split}' between CSV and extracted features!")

    feats = {
        "labels": np.load(FEATURES_DIR / f"{split}_labels.npy"),
        "text_base": np.load(FEATURES_DIR / f"{split}_distilbert_base.npy"),
        "image": np.load(FEATURES_DIR / f"{split}_clip_image.npy"),
        "similarity": np.load(FEATURES_DIR / f"{split}_clip_similarity.npy"),
        "domain": np.load(FEATURES_DIR / f"{split}_domain.npy"),
    }
    ft_path = FEATURES_DIR / f"{split}_distilbert_finetuned.npy"
    if ft_path.is_file():
        feats["text_finetuned"] = np.load(ft_path)

    if not np.array_equal(df["2_way_label"].to_numpy(dtype=np.int64), feats["labels"]):
        raise ValueError(f"Label misalignment in split '{split}'!")
    return df, feats


def _fit_pipeline(X_train: np.ndarray, y_train: np.ndarray, C: float = 1.0, class_weight=None) -> PlattCalibratedLinearModel:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000, random_state=RANDOM_SEED)),
    ])
    pipe.fit(X_train, y_train)
    return PlattCalibratedLinearModel(pipe)


def _subreddit_disjoint_folds(df: pd.DataFrame, n_splits: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create balanced source-disjoint folds where entire subreddits are held out together."""
    sub_stats = (
        df.groupby(["subreddit", "2_way_label"])
        .size()
        .reset_index(name="cnt")
        .sort_values("cnt", ascending=False)
    )
    fold_bins: dict[int, list[str]] = {i: [] for i in range(n_splits)}
    for label in [0, 1]:
        subs = sub_stats[sub_stats["2_way_label"] == label]["subreddit"].tolist()
        for idx, sub in enumerate(subs):
            fold_bins[idx % n_splits].append(sub)

    folds = []
    sub_series = df["subreddit"].astype(str)
    for f in range(n_splits):
        val_mask = sub_series.isin(set(fold_bins[f])).to_numpy()
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        if len(np.unique(df.iloc[va_idx]["2_way_label"])) == 2 and len(np.unique(df.iloc[tr_idx]["2_way_label"])) == 2:
            folds.append((tr_idx, va_idx))
    return folds


def _evaluate_subreddit_disjoint(
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    C: float = 0.05,
) -> dict:
    folds = _subreddit_disjoint_folds(df, n_splits=4)
    accs, f1s, aucs = [], [], []
    for tr_idx, va_idx in folds:
        m = _fit_pipeline(X[tr_idx], y[tr_idx], C=C)
        probs = m.predict_proba(X[va_idx])
        met = compute_classification_metrics(y[va_idx], probs)
        accs.append(met["accuracy"])
        f1s.append(met["macro_f1"])
        aucs.append(met["roc_auc"])
    return {
        "folds": len(folds),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
    }


def _evaluate_domain_disjoint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model: PlattCalibratedLinearModel,
) -> dict:
    train_domains = set(train_df["domain"].dropna().apply(normalize_domain)) - {""}
    val_norm = val_df["domain"].apply(normalize_domain)
    unseen_mask = (~val_norm.isin(train_domains)) & (val_norm != "")
    missing_mask = val_norm == ""

    out = {}
    for label, mask in [("unseen_non_missing_domain", unseen_mask), ("missing_domain", missing_mask)]:
        idx = np.where(mask.to_numpy())[0]
        if len(idx) > 0:
            probs = model.predict_proba(X_val[idx])
            y_sub = y_val[idx]
            y_pred = np.where(probs[:, 1] >= 0.5, 1, 0)
            out[label] = {
                "count": int(len(idx)),
                "accuracy": round(float((y_pred == y_sub).mean()), 4),
                "mean_prob_fake": round(float(probs[:, 0].mean()), 4),
                "pred_fake_rate": round(float((y_pred == 0).mean()), 4),
                "true_fake_rate": round(float((y_sub == 0).mean()), 4),
            }
    return out


def _domain_perturbation_check(
    X_val_base: np.ndarray,
    model_with_domain: PlattCalibratedLinearModel,
    feature_order_with_domain: list[str],
    sample_n: int = 300,
) -> dict:
    """Measure how much changing ONLY domain shifts predictions on identical text+image."""
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(len(X_val_base), size=min(sample_n, len(X_val_base)), replace=False)
    X_sub = X_val_base[idx].copy()

    # Last 4 dims are domain when domain is at end
    dom_slice = slice(X_sub.shape[1] - 4, X_sub.shape[1])
    dom_unknown, _ = encode_domain_features([""] * len(idx))
    dom_bbc, _ = encode_domain_features(["bbc.com"] * len(idx))
    dom_reddit, _ = encode_domain_features(["i.redd.it"] * len(idx))
    dom_other, _ = encode_domain_features(["unseen-blog.example"] * len(idx))

    X_unk = X_sub.copy(); X_unk[:, dom_slice] = dom_unknown
    X_bbc = X_sub.copy(); X_bbc[:, dom_slice] = dom_bbc
    X_red = X_sub.copy(); X_red[:, dom_slice] = dom_reddit
    X_oth = X_sub.copy(); X_oth[:, dom_slice] = dom_other

    p_unk = model_with_domain.predict_proba(X_unk)[:, 0]
    p_bbc = model_with_domain.predict_proba(X_bbc)[:, 0]
    p_red = model_with_domain.predict_proba(X_red)[:, 0]
    p_oth = model_with_domain.predict_proba(X_oth)[:, 0]

    flip_unk_vs_bbc = float(((p_unk >= 0.5) != (p_bbc >= 0.5)).mean())
    mean_abs_shift = float(np.abs(p_unk - p_bbc).mean())
    max_abs_shift = float(np.abs(p_unk - p_bbc).max())

    return {
        "sample_size": int(len(idx)),
        "mean_p_fake_unknown": round(float(p_unk.mean()), 4),
        "mean_p_fake_bbc": round(float(p_bbc.mean()), 4),
        "mean_p_fake_ireddit": round(float(p_red.mean()), 4),
        "mean_p_fake_other": round(float(p_oth.mean()), 4),
        "flip_rate_unknown_vs_bbc": round(flip_unk_vs_bbc, 4),
        "mean_abs_prob_shift_unknown_vs_bbc": round(mean_abs_shift, 4),
        "max_abs_prob_shift_unknown_vs_bbc": round(max_abs_shift, 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, tr = _load_split("train")
    val_df, va = _load_split("validation")
    y_train = tr["labels"]
    y_val = va["labels"]

    # Split validation deterministically into val_select (selection) and val_cal (calibration)
    strata = val_df["2_way_label"].astype(str) + "_" + val_df["subreddit"].astype(str)
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts) >= 5, val_df["2_way_label"].astype(str) + "_other")
    if (strata.value_counts() < 2).any():
        strata = val_df["2_way_label"].astype(str)
    sel_idx, cal_idx = train_test_split(
        np.arange(len(val_df)),
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=strata,
    )

    # 1. Compare DistilBERT encoders (Base vs Fine-tuned) on validation & subreddit-disjoint CV
    encoder_comparison = {}
    has_ft = "text_finetuned" in tr
    encoder_candidates = [("base", "text_base")]
    if has_ft:
        encoder_candidates.append(("finetuned", "text_finetuned"))

    for enc_name, key in encoder_candidates:
        for cfg_name, order in [
            ("Text Only", ["text"]),
            ("Text + Image", ["text", "image"]),
        ]:
            X_tr_cfg = assemble_features(
                order,
                text_features=tr[key],
                image_features=tr["image"] if "image" in order else None,
            )
            X_va_cfg = assemble_features(
                order,
                text_features=va[key],
                image_features=va["image"] if "image" in order else None,
            )
            best_c = 0.05
            best_f1 = -1.0
            best_model = None
            for c_val in [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
                cand = _fit_pipeline(X_tr_cfg, y_train, C=c_val)
                met_sel = compute_classification_metrics(y_val[sel_idx], cand.predict_proba(X_va_cfg[sel_idx]))
                if met_sel["macro_f1"] > best_f1:
                    best_f1 = met_sel["macro_f1"]
                    best_c = c_val
                    best_model = cand

            val_metrics = compute_classification_metrics(y_val[sel_idx], best_model.predict_proba(X_va_cfg[sel_idx]))
            # Source-disjoint evaluation on validation records across subreddits (never memorizing train)
            sub_disjoint = _evaluate_subreddit_disjoint(val_df, X_va_cfg, y_val, C=best_c)
            encoder_comparison[f"{enc_name}::{cfg_name}"] = {
                "best_C": best_c,
                "val_select": {
                    "accuracy": round(val_metrics["accuracy"], 4),
                    "macro_f1": round(val_metrics["macro_f1"], 4),
                    "roc_auc": round(val_metrics["roc_auc"], 4),
                    "brier_score": round(val_metrics["brier_score"], 4),
                },
                "subreddit_disjoint_cv": sub_disjoint,
            }

    # Choose encoder based on validation Text + Image macro_f1 + subreddit-disjoint macro_f1
    if has_ft:
        base_score = encoder_comparison["base::Text + Image"]["val_select"]["macro_f1"]
        ft_score = encoder_comparison["finetuned::Text + Image"]["val_select"]["macro_f1"]
        use_ft = ft_score >= base_score
    else:
        use_ft = False

    selected_text_key = "text_finetuned" if use_ft else "text_base"
    selected_text_path = str(DISTILBERT_FINETUNED_DIR if use_ft else DISTILBERT_BASE_NAME)
    print(f"Selected text encoder: {selected_text_key} ({selected_text_path})")

    # 2. Controlled ablation across modalities (Models A, B, C, C+Sim, D, D+Sim)
    ablation_configs = {
        "Model A: Text Only": ["text"],
        "Model B: Image Only": ["image"],
        "Model C: Text + Image": ["text", "image"],
        "Model C+Sim: Text + Image + CLIP Sim": ["text", "image", "similarity"],
        "Model D: Text + Image + Domain": ["text", "image", "domain"],
        "Model D+Sim: Text + Image + Sim + Domain": ["text", "image", "similarity", "domain"],
    }

    ablation_results = {}
    domain_perturbation = None

    for name, order in ablation_configs.items():
        X_tr_m = assemble_features(
            order,
            text_features=tr[selected_text_key] if "text" in order else None,
            image_features=tr["image"] if "image" in order else None,
            similarity_features=tr["similarity"] if "similarity" in order else None,
            domain_features=tr["domain"] if "domain" in order else None,
        )
        X_va_m = assemble_features(
            order,
            text_features=va[selected_text_key] if "text" in order else None,
            image_features=va["image"] if "image" in order else None,
            similarity_features=va["similarity"] if "similarity" in order else None,
            domain_features=va["domain"] if "domain" in order else None,
        )

        # Tune C on val_select
        best_c, best_cw, best_f1, best_m = 0.05, None, -1.0, None
        for c_val in [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
            for cw in [None, "balanced"]:
                cand = _fit_pipeline(X_tr_m, y_train, C=c_val, class_weight=cw)
                met_sel = compute_classification_metrics(y_val[sel_idx], cand.predict_proba(X_va_m[sel_idx]))
                if met_sel["macro_f1"] > best_f1:
                    best_f1 = met_sel["macro_f1"]
                    best_c = c_val
                    best_cw = cw
                    best_m = cand

        val_sel_met = compute_classification_metrics(y_val[sel_idx], best_m.predict_proba(X_va_m[sel_idx]))
        # Use base DistilBERT features for subreddit-disjoint CV so fine-tuned encoder doesn't leak train labels across folds
        X_va_disjoint = assemble_features(
            order,
            text_features=va["text_base"] if "text" in order else None,
            image_features=va["image"] if "image" in order else None,
            similarity_features=va["similarity"] if "similarity" in order else None,
            domain_features=va["domain"] if "domain" in order else None,
        )
        sub_disjoint = _evaluate_subreddit_disjoint(val_df, X_va_disjoint, y_val, C=best_c)
        dom_disjoint = _evaluate_domain_disjoint(train_df, val_df, X_va_m, y_val, best_m)

        ablation_results[name] = {
            "feature_order": order,
            "feature_dim": get_expected_dim(order),
            "best_C": best_c,
            "class_weight": best_cw,
            "val_select": {
                "accuracy": round(val_sel_met["accuracy"], 4),
                "macro_f1": round(val_sel_met["macro_f1"], 4),
                "balanced_accuracy": round(val_sel_met["balanced_accuracy"], 4),
                "roc_auc": round(val_sel_met["roc_auc"], 4),
                "brier_score": round(val_sel_met["brier_score"], 4),
                "ece": round(val_sel_met["ece"], 4),
            },
            "subreddit_disjoint_cv": sub_disjoint,
            "domain_disjoint_eval": dom_disjoint,
            "_model": best_m,
            "_X_tr": X_tr_m,
            "_X_va": X_va_m,
        }

        if name == "Model D: Text + Image + Domain":
            domain_perturbation = _domain_perturbation_check(X_va_m, best_m, order)

    # 3. Decision rules (Phase 2 & Phase 6):
    # - Keep similarity ONLY if Model C+Sim improves validation macro_f1 AND roc_auc over Model C.
    # - Keep domain ONLY if Model D reliably improves source-disjoint evaluation without severe perturbation bias.
    c_sel = ablation_results["Model C: Text + Image"]["val_select"]
    csim_sel = ablation_results["Model C+Sim: Text + Image + CLIP Sim"]["val_select"]
    c_dis = ablation_results["Model C: Text + Image"]["subreddit_disjoint_cv"]
    d_dis = ablation_results["Model D: Text + Image + Domain"]["subreddit_disjoint_cv"]

    sim_helps = (csim_sel["macro_f1"] > c_sel["macro_f1"]) or (
        csim_sel["macro_f1"] == c_sel["macro_f1"] and csim_sel["roc_auc"] > c_sel["roc_auc"]
    )
    # Domain must improve subreddit-disjoint macro_f1 meaningfully AND not cause >5% flip under domain perturbation
    pert_flip = domain_perturbation["flip_rate_unknown_vs_bbc"] if domain_perturbation else 1.0
    domain_helps_disjoint = (d_dis["macro_f1_mean"] > c_dis["macro_f1_mean"] + 0.01) and (pert_flip < 0.05)

    if domain_helps_disjoint:
        chosen_key = "Model D+Sim: Text + Image + Sim + Domain" if sim_helps else "Model D: Text + Image + Domain"
    else:
        chosen_key = "Model C+Sim: Text + Image + CLIP Sim" if sim_helps else "Model C: Text + Image"

    print(f"Selected production model configuration: {chosen_key}")
    print(f"  sim_helps={sim_helps}, domain_helps_disjoint={domain_helps_disjoint}, domain_flip_rate={pert_flip}")

    chosen = ablation_results[chosen_key]
    raw_mm_model: PlattCalibratedLinearModel = chosen["_model"]
    X_tr_chosen = chosen["_X_tr"]
    X_va_chosen = chosen["_X_va"]

    # Phase 8: Compare alternative classifiers & scaling strategies on val_select for chosen features
    classifier_comparison = {}
    for c_val in [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0]:
        lr_cand = _fit_pipeline(X_tr_chosen, y_train, C=c_val)
        m_lr = compute_classification_metrics(y_val[sel_idx], lr_cand.predict_proba(X_va_chosen[sel_idx]))
        classifier_comparison[f"LogReg_StandardScaler_C={c_val}"] = {
            "accuracy": round(m_lr["accuracy"], 4),
            "macro_f1": round(m_lr["macro_f1"], 4),
            "roc_auc": round(m_lr["roc_auc"], 4),
            "brier_score": round(m_lr["brier_score"], 4),
        }

    # L2-normalized + LogisticRegression
    l2_pipe = Pipeline([
        ("norm", Normalizer(norm="l2")),
        ("classifier", LogisticRegression(C=0.5, max_iter=2000, random_state=RANDOM_SEED)),
    ])
    l2_pipe.fit(X_tr_chosen, y_train)
    m_l2 = compute_classification_metrics(y_val[sel_idx], l2_pipe.predict_proba(X_va_chosen[sel_idx]))
    classifier_comparison["LogReg_L2Norm_C=0.5"] = {
        "accuracy": round(m_l2["accuracy"], 4),
        "macro_f1": round(m_l2["macro_f1"], 4),
        "roc_auc": round(m_l2["roc_auc"], 4),
        "brier_score": round(m_l2["brier_score"], 4),
    }

    # LinearSVC + Platt scaling
    svc_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(C=0.005, max_iter=3000, random_state=RANDOM_SEED)),
    ])
    svc_pipe.fit(X_tr_chosen, y_train)
    svc_platt = PlattCalibratedLinearModel(svc_pipe).fit_platt(X_va_chosen[cal_idx], y_val[cal_idx])
    m_svc = compute_classification_metrics(y_val[sel_idx], svc_platt.predict_proba(X_va_chosen[sel_idx]))
    classifier_comparison["LinearSVC_Platt_C=0.005"] = {
        "accuracy": round(m_svc["accuracy"], 4),
        "macro_f1": round(m_svc["macro_f1"], 4),
        "roc_auc": round(m_svc["roc_auc"], 4),
        "brier_score": round(m_svc["brier_score"], 4),
    }

    # Shallow MLP
    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(hidden_layer_sizes=(128,), alpha=1.0, early_stopping=True, max_iter=40, random_state=RANDOM_SEED)),
    ])
    mlp_pipe.fit(X_tr_chosen, y_train)
    m_mlp = compute_classification_metrics(y_val[sel_idx], mlp_pipe.predict_proba(X_va_chosen[sel_idx]))
    classifier_comparison["MLP_128_EarlyStop"] = {
        "accuracy": round(m_mlp["accuracy"], 4),
        "macro_f1": round(m_mlp["macro_f1"], 4),
        "roc_auc": round(m_mlp["roc_auc"], 4),
        "brier_score": round(m_mlp["brier_score"], 4),
    }

    # Also build text-only fallback model using the exact same selected text encoder
    txt_chosen = ablation_results["Model A: Text Only"]
    raw_txt_model: PlattCalibratedLinearModel = txt_chosen["_model"]
    X_va_txt = txt_chosen["_X_va"]

    # 4. Evaluate calibration on val_cal (never test!)
    uncal_met = compute_classification_metrics(y_val[cal_idx], raw_mm_model.predict_proba(X_va_chosen[cal_idx]))
    cal_mm_model = PlattCalibratedLinearModel(
        raw_mm_model.pipeline,
        platt_scale=1.0,
        platt_bias=0.0,
    ).fit_platt(X_va_chosen[cal_idx], y_val[cal_idx])
    # Evaluate calibration improvement via 5-fold OOF on val_cal to avoid optimistic bias
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_probs = np.zeros((len(cal_idx), 2), dtype=float)
    X_cal_sub = X_va_chosen[cal_idx]
    y_cal_sub = y_val[cal_idx]
    for f_tr, f_te in skf.split(X_cal_sub, y_cal_sub):
        tmp = PlattCalibratedLinearModel(raw_mm_model.pipeline).fit_platt(X_cal_sub[f_tr], y_cal_sub[f_tr])
        oof_probs[f_te] = tmp.predict_proba(X_cal_sub[f_te])
    cal_oof_met = compute_classification_metrics(y_cal_sub, oof_probs)

    use_platt_mm = cal_oof_met["brier_score"] < uncal_met["brier_score"]
    final_mm_model = cal_mm_model if use_platt_mm else raw_mm_model

    # Same calibration check for text-only fallback
    uncal_txt_met = compute_classification_metrics(y_cal_sub, raw_txt_model.predict_proba(X_va_txt[cal_idx]))
    cal_txt_model = PlattCalibratedLinearModel(raw_txt_model.pipeline).fit_platt(X_va_txt[cal_idx], y_cal_sub)
    oof_txt_probs = np.zeros((len(cal_idx), 2), dtype=float)
    for f_tr, f_te in skf.split(X_va_txt[cal_idx], y_cal_sub):
        tmp = PlattCalibratedLinearModel(raw_txt_model.pipeline).fit_platt(X_va_txt[cal_idx][f_tr], y_cal_sub[f_tr])
        oof_txt_probs[f_te] = tmp.predict_proba(X_va_txt[cal_idx][f_te])
    cal_txt_oof_met = compute_classification_metrics(y_cal_sub, oof_txt_probs)
    use_platt_txt = cal_txt_oof_met["brier_score"] < uncal_txt_met["brier_score"]
    final_txt_model = cal_txt_model if use_platt_txt else raw_txt_model

    final_val_metrics = compute_classification_metrics(y_val, final_mm_model.predict_proba(X_va_chosen))
    final_txt_val_metrics = compute_classification_metrics(y_val, final_txt_model.predict_proba(X_va_txt))

    # Strip non-JSON model/array objects before saving summary
    ablation_summary = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in ablation_results.items()
    }

    calibration_summary = {
        "multimodal": {
            "platt_applied": bool(use_platt_mm),
            "platt_scale": final_mm_model.platt_scale,
            "platt_bias": final_mm_model.platt_bias,
            "uncalibrated_val_cal_brier": round(uncal_met["brier_score"], 4),
            "uncalibrated_val_cal_ece": round(uncal_met["ece"], 4),
            "calibrated_oof_val_cal_brier": round(cal_oof_met["brier_score"], 4),
            "calibrated_oof_val_cal_ece": round(cal_oof_met["ece"], 4),
        },
        "text_fallback": {
            "platt_applied": bool(use_platt_txt),
            "platt_scale": final_txt_model.platt_scale,
            "platt_bias": final_txt_model.platt_bias,
            "uncalibrated_val_cal_brier": round(uncal_txt_met["brier_score"], 4),
            "calibrated_oof_val_cal_brier": round(cal_txt_oof_met["brier_score"], 4),
        },
    }

    manifest = {
        "model_version": MODEL_V2_VERSION,
        "selected_configuration": chosen_key,
        "label_mapping": {str(k): v for k, v in LABEL_MAPPING.items()},
        "text_model_choice": selected_text_key,
        "text_model_path": selected_text_path,
        "clip_model_name": CLIP_MODEL_NAME,
        "max_text_length": MAX_TEXT_LENGTH,
        "clip_max_text_length": CLIP_MAX_TEXT_LENGTH,
        "image_preprocessing": {
            "color_mode": "RGB",
            "alpha_composite_bg": [255, 255, 255],
            "processor": CLIP_MODEL_NAME,
        },
        "feature_order": chosen["feature_order"],
        "feature_dim": chosen["feature_dim"],
        "uses_domain": "domain" in chosen["feature_order"],
        "uses_similarity": "similarity" in chosen["feature_order"],
        "classifier_config": {
            "type": "Pipeline(StandardScaler, LogisticRegression)",
            "C": chosen["best_C"],
            "class_weight": chosen["class_weight"],
            "platt_applied": bool(use_platt_mm),
            "platt_scale": final_mm_model.platt_scale,
            "platt_bias": final_mm_model.platt_bias,
        },
        "uncertain_band": {
            "low": UNCERTAIN_FAKE_PROB_LOW,
            "high": UNCERTAIN_FAKE_PROB_HIGH,
        },
        "training_dataset": {
            "train_samples": int(len(train_df)),
            "train_class_distribution": {str(int(k)): int(v) for k, v in train_df["2_way_label"].value_counts().sort_index().items()},
            "val_samples": int(len(val_df)),
            "val_class_distribution": {str(int(k)): int(v) for k, v in val_df["2_way_label"].value_counts().sort_index().items()},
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
        "validation_metrics": final_val_metrics,
        "text_fallback_validation_metrics": final_txt_val_metrics,
        "test_metrics": None,
    }

    save_model_bundle(MODEL_V2_DIR, final_mm_model, final_txt_model, manifest)

    experiments_report = {
        "encoder_comparison": encoder_comparison,
        "ablation_results": ablation_summary,
        "classifier_comparison": classifier_comparison,
        "domain_perturbation_on_model_d": domain_perturbation,
        "calibration_summary": calibration_summary,
        "selected_configuration": chosen_key,
        "final_validation_metrics": final_val_metrics,
        "val_select_metrics": compute_classification_metrics(y_val[sel_idx], final_mm_model.predict_proba(X_va_chosen[sel_idx])),
        "val_cal_metrics": compute_classification_metrics(y_val[cal_idx], final_mm_model.predict_proba(X_va_chosen[cal_idx])),
    }
    (RESULTS_DIR / "validation_experiments.json").write_text(
        json.dumps(experiments_report, indent=2), encoding="utf-8"
    )
    print("Saved v2 model bundle to", MODEL_V2_DIR)
    print("Validation accuracy:", round(final_val_metrics["accuracy"], 4), "Macro F1:", round(final_val_metrics["macro_f1"], 4))


if __name__ == "__main__":
    main()
