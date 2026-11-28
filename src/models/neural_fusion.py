"""Non-linear Gated Multimodal Fusion Network, Text-Only Neural Head, and Ensemble/Calibration."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.constants import (
    CLIP_EMBEDDING_DIM,
    CROSS_MODAL_DIM,
    LABEL_FAKE,
    LABEL_MAPPING,
    LABEL_REAL,
    MODEL_V3_VERSION,
    NLI_FEATURE_DIM,
    RANDOM_SEED,
    TEXT_EMBEDDING_DIM,
    TEXT_LOGITS_DIM,
)


def compute_cross_modal_features(
    clip_image: np.ndarray, clip_text: np.ndarray
) -> np.ndarray:
    """Build 1,025-dim interaction vector: [img*txt (512), |img-txt| (512), cos_sim (1)]."""
    img = np.asarray(clip_image, dtype=np.float32)
    txt = np.asarray(clip_text, dtype=np.float32)
    if img.ndim == 1:
        img = img.reshape(1, -1)
    if txt.ndim == 1:
        txt = txt.reshape(1, -1)
    img = img / np.clip(np.linalg.norm(img, axis=1, keepdims=True), 1e-12, None)
    txt = txt / np.clip(np.linalg.norm(txt, axis=1, keepdims=True), 1e-12, None)
    prod = img * txt
    diff = np.abs(img - txt)
    sim = np.sum(prod, axis=1, keepdims=True)
    return np.concatenate([prod, diff, sim], axis=1).astype(np.float32)


class GatedMultimodalNet(nn.Module):
    """Residual Gated Multimodal Neural Classifier over Text, NLI, Image, and Cross-Modal features."""

    def __init__(
        self,
        text_dim: int = TEXT_EMBEDDING_DIM + TEXT_LOGITS_DIM,
        nli_dim: int = NLI_FEATURE_DIM,
        image_dim: int = CLIP_EMBEDDING_DIM,
        xmodal_dim: int = CROSS_MODAL_DIM,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.nli_enc = nn.Sequential(
            nn.Linear(nli_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(48, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.image_enc = nn.Sequential(
            nn.Linear(image_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.xmodal_enc = nn.Sequential(
            nn.Linear(xmodal_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        total_lat = 128 + 48 + 128 + 128
        self.gate = nn.Sequential(
            nn.Linear(total_lat, 64),
            nn.GELU(),
            nn.Linear(64, 4),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_lat, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 2),
        )
        # Residual text+nli skip stabilizes predictions when images are neutral/unseen
        self.text_skip = nn.Linear(128 + 48, 2)

    def forward(
        self,
        x_text: torch.Tensor,
        x_nli: torch.Tensor,
        x_image: torch.Tensor,
        x_xmodal: torch.Tensor,
    ) -> torch.Tensor:
        h_t = self.text_enc(x_text)
        h_n = self.nli_enc(x_nli)
        h_i = self.image_enc(x_image)
        h_x = self.xmodal_enc(x_xmodal)

        cat = torch.cat([h_t, h_n, h_i, h_x], dim=1)
        g = self.gate(cat)
        gated = torch.cat([
            h_t * (0.5 + g[:, 0:1]),
            h_n * (0.5 + g[:, 1:2]),
            h_i * g[:, 2:3],
            h_x * g[:, 3:4],
        ], dim=1)
        logits = self.head(gated) + 0.35 * self.text_skip(torch.cat([h_t, h_n], dim=1))
        return logits


class TextOnlyNeuralNet(nn.Module):
    """Non-linear classifier over Text + NLI features for text-only screening."""

    def __init__(
        self,
        text_dim: int = TEXT_EMBEDDING_DIM + TEXT_LOGITS_DIM,
        nli_dim: int = NLI_FEATURE_DIM,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.nli_enc = nn.Sequential(
            nn.Linear(nli_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(96 + 32, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, x_text: torch.Tensor, x_nli: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.text_enc(x_text), self.nli_enc(x_nli)], dim=1))


class NeuralEnsemblePredictor:
    """Calibrated blend of GatedMultimodalNet + Regularized Linear Logit Model."""

    def __init__(
        self,
        scalers: Dict[str, StandardScaler],
        neural_state_dict: dict,
        linear_model: LogisticRegression,
        linear_scaler: StandardScaler,
        blend_alpha: float = 0.75,
        platt_scale: float = 1.0,
        platt_bias: float = 0.0,
        modality_means: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.scalers = scalers
        self.neural_state_dict = neural_state_dict
        self.linear_model = linear_model
        self.linear_scaler = linear_scaler
        self.blend_alpha = float(blend_alpha)
        self.platt_scale = float(platt_scale)
        self.platt_bias = float(platt_bias)
        self.modality_means = modality_means or {}
        self.classes_ = np.array([LABEL_FAKE, LABEL_REAL], dtype=np.int64)
        self._net: Optional[GatedMultimodalNet] = None

    def _get_net(self) -> GatedMultimodalNet:
        if self._net is None:
            net = GatedMultimodalNet()
            net.load_state_dict(self.neural_state_dict)
            net.eval()
            self._net = net
        return self._net

    def raw_real_minus_fake_logit(
        self,
        text_feats: np.ndarray,
        nli_feats: np.ndarray,
        image_feats: np.ndarray,
        xmodal_feats: np.ndarray,
    ) -> np.ndarray:
        """Compute uncalibrated log-odds of Real (1) minus Fake (0)."""
        st = self.scalers["text"].transform(text_feats).astype(np.float32)
        sn = self.scalers["nli"].transform(nli_feats).astype(np.float32)
        si = self.scalers["image"].transform(image_feats).astype(np.float32)
        sx = self.scalers["xmodal"].transform(xmodal_feats).astype(np.float32)

        net = self._get_net()
        with torch.inference_mode():
            logits = net(
                torch.from_numpy(st),
                torch.from_numpy(sn),
                torch.from_numpy(si),
                torch.from_numpy(sx),
            ).numpy()
        neural_margin = logits[:, 1] - logits[:, 0]

        if self.blend_alpha < 1.0:
            lin_in = self.linear_scaler.transform(
                np.concatenate([text_feats, nli_feats, image_feats, xmodal_feats], axis=1)
            )
            lin_margin = self.linear_model.decision_function(lin_in)
            return self.blend_alpha * neural_margin + (1.0 - self.blend_alpha) * lin_margin
        return neural_margin

    def decision_function_blocks(
        self,
        text_feats: np.ndarray,
        nli_feats: np.ndarray,
        image_feats: np.ndarray,
        xmodal_feats: np.ndarray,
    ) -> np.ndarray:
        """Calibrated log-odds for class 1 (Real) vs class 0 (Fake)."""
        raw = self.raw_real_minus_fake_logit(text_feats, nli_feats, image_feats, xmodal_feats)
        return self.platt_scale * raw + self.platt_bias

    def predict_proba_blocks(
        self,
        text_feats: np.ndarray,
        nli_feats: np.ndarray,
        image_feats: np.ndarray,
        xmodal_feats: np.ndarray,
    ) -> np.ndarray:
        z = np.clip(self.decision_function_blocks(text_feats, nli_feats, image_feats, xmodal_feats), -50.0, 50.0)
        p_real = 1.0 / (1.0 + np.exp(-z))
        p_fake = 1.0 - p_real
        return np.column_stack([p_fake, p_real])

    def fit_platt(
        self,
        text_feats: np.ndarray,
        nli_feats: np.ndarray,
        image_feats: np.ndarray,
        xmodal_feats: np.ndarray,
        y: np.ndarray,
    ) -> "NeuralEnsemblePredictor":
        raw = self.raw_real_minus_fake_logit(text_feats, nli_feats, image_feats, xmodal_feats).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(raw, y)
        scale = float(lr.coef_[0, 0])
        bias = float(lr.intercept_[0])
        if scale > 0:
            self.platt_scale = scale
            self.platt_bias = bias
        return self


class TextOnlyEnsemblePredictor:
    """Calibrated blend of TextOnlyNeuralNet + Regularized LogisticRegression over Text + NLI."""

    def __init__(
        self,
        scalers: Dict[str, StandardScaler],
        neural_state_dict: dict,
        linear_model: LogisticRegression,
        linear_scaler: StandardScaler,
        blend_alpha: float = 0.70,
        platt_scale: float = 1.0,
        platt_bias: float = 0.0,
        modality_means: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.scalers = scalers
        self.neural_state_dict = neural_state_dict
        self.linear_model = linear_model
        self.linear_scaler = linear_scaler
        self.blend_alpha = float(blend_alpha)
        self.platt_scale = float(platt_scale)
        self.platt_bias = float(platt_bias)
        self.modality_means = modality_means or {}
        self.classes_ = np.array([LABEL_FAKE, LABEL_REAL], dtype=np.int64)
        self._net: Optional[TextOnlyNeuralNet] = None

    def _get_net(self) -> TextOnlyNeuralNet:
        if self._net is None:
            net = TextOnlyNeuralNet()
            net.load_state_dict(self.neural_state_dict)
            net.eval()
            self._net = net
        return self._net

    def raw_real_minus_fake_logit(self, text_feats: np.ndarray, nli_feats: np.ndarray) -> np.ndarray:
        st = self.scalers["text"].transform(text_feats).astype(np.float32)
        sn = self.scalers["nli"].transform(nli_feats).astype(np.float32)
        net = self._get_net()
        with torch.inference_mode():
            logits = net(torch.from_numpy(st), torch.from_numpy(sn)).numpy()
        neural_margin = logits[:, 1] - logits[:, 0]
        if self.blend_alpha < 1.0:
            lin_in = self.linear_scaler.transform(np.concatenate([text_feats, nli_feats], axis=1))
            lin_margin = self.linear_model.decision_function(lin_in)
            return self.blend_alpha * neural_margin + (1.0 - self.blend_alpha) * lin_margin
        return neural_margin

    def decision_function_blocks(self, text_feats: np.ndarray, nli_feats: np.ndarray) -> np.ndarray:
        raw = self.raw_real_minus_fake_logit(text_feats, nli_feats)
        return self.platt_scale * raw + self.platt_bias

    def predict_proba_blocks(self, text_feats: np.ndarray, nli_feats: np.ndarray) -> np.ndarray:
        z = np.clip(self.decision_function_blocks(text_feats, nli_feats), -50.0, 50.0)
        p_real = 1.0 / (1.0 + np.exp(-z))
        p_fake = 1.0 - p_real
        return np.column_stack([p_fake, p_real])

    def fit_platt(self, text_feats: np.ndarray, nli_feats: np.ndarray, y: np.ndarray) -> "TextOnlyEnsemblePredictor":
        raw = self.raw_real_minus_fake_logit(text_feats, nli_feats).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(raw, y)
        scale = float(lr.coef_[0, 0])
        bias = float(lr.intercept_[0])
        if scale > 0:
            self.platt_scale = scale
            self.platt_bias = bias
        return self


def train_gated_multimodal_net(
    tr_blocks: Dict[str, np.ndarray],
    y_train: np.ndarray,
    va_blocks: Dict[str, np.ndarray],
    y_val: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = RANDOM_SEED,
) -> tuple[dict, Dict[str, StandardScaler], Dict[str, np.ndarray], list[dict]]:
    """Train GatedMultimodalNet with modality-dropout and early stopping on validation AUC+F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scalers = {k: StandardScaler().fit(tr_blocks[k]) for k in ("text", "nli", "image", "xmodal")}
    means = {k: tr_blocks[k].mean(axis=0, keepdims=True).astype(np.float32) for k in ("text", "nli", "image", "xmodal")}

    X_tr = {k: scalers[k].transform(tr_blocks[k]).astype(np.float32) for k in scalers}
    X_va = {k: scalers[k].transform(va_blocks[k]).astype(np.float32) for k in scalers}
    y_tr_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    w_tr = np.ones(len(y_train), dtype=np.float32) if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)

    net = GatedMultimodalNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)

    rng = np.random.default_rng(seed)
    n = len(y_train)
    best_score = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n)
        ep_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bt = torch.from_numpy(X_tr["text"][idx])
            bn = torch.from_numpy(X_tr["nli"][idx])
            bi = torch.from_numpy(X_tr["image"][idx]).clone()
            bx = torch.from_numpy(X_tr["xmodal"][idx]).clone()
            by = y_tr_t[idx]
            bw = torch.from_numpy(w_tr[idx])

            # Modality dropout (15%) forces text+nli robustness when images are noisy/neutral
            drop_mask = rng.random(len(idx)) < 0.15
            if drop_mask.any():
                bi[drop_mask] = 0.0
                bx[drop_mask] = 0.0

            optimizer.zero_grad()
            logits = net(bt, bn, bi, bx)
            loss_vec = criterion(logits, by)
            loss = (loss_vec * bw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item()) * len(idx)

        scheduler.step()
        net.eval()
        with torch.inference_mode():
            vlogits = net(
                torch.from_numpy(X_va["text"]),
                torch.from_numpy(X_va["nli"]),
                torch.from_numpy(X_va["image"]),
                torch.from_numpy(X_va["xmodal"]),
            )
            vprobs = torch.softmax(vlogits, dim=-1).numpy()
        vpred = np.argmax(vprobs, axis=1)
        vf1 = float(f1_score(y_val, vpred, average="macro"))
        vauc = float(roc_auc_score(y_val, vprobs[:, 1]))
        score = 0.5 * vf1 + 0.5 * vauc
        history.append({"epoch": ep, "loss": round(ep_loss / n, 4), "val_macro_f1": round(vf1, 4), "val_auc": round(vauc, 4)})
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    return best_state, scalers, means, history


def train_text_only_neural_net(
    tr_text: np.ndarray,
    tr_nli: np.ndarray,
    y_train: np.ndarray,
    va_text: np.ndarray,
    va_nli: np.ndarray,
    y_val: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    seed: int = RANDOM_SEED,
) -> tuple[dict, Dict[str, StandardScaler], Dict[str, np.ndarray]]:
    """Train TextOnlyNeuralNet over Text + NLI features."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scalers = {
        "text": StandardScaler().fit(tr_text),
        "nli": StandardScaler().fit(tr_nli),
    }
    means = {
        "text": tr_text.mean(axis=0, keepdims=True).astype(np.float32),
        "nli": tr_nli.mean(axis=0, keepdims=True).astype(np.float32),
    }

    X_tr_t = scalers["text"].transform(tr_text).astype(np.float32)
    X_tr_n = scalers["nli"].transform(tr_nli).astype(np.float32)
    X_va_t = scalers["text"].transform(va_text).astype(np.float32)
    X_va_n = scalers["nli"].transform(va_nli).astype(np.float32)
    y_tr_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    w_tr = np.ones(len(y_train), dtype=np.float32) if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)

    net = TextOnlyNeuralNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)

    rng = np.random.default_rng(seed)
    n = len(y_train)
    best_score = -1.0
    best_state = None

    for _ in range(epochs):
        net.train()
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = net(torch.from_numpy(X_tr_t[idx]), torch.from_numpy(X_tr_n[idx]))
            loss = (criterion(logits, y_tr_t[idx]) * torch.from_numpy(w_tr[idx])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        net.eval()
        with torch.inference_mode():
            vprobs = torch.softmax(net(torch.from_numpy(X_va_t), torch.from_numpy(X_va_n)), dim=-1).numpy()
        vf1 = float(f1_score(y_val, np.argmax(vprobs, axis=1), average="macro"))
        vauc = float(roc_auc_score(y_val, vprobs[:, 1]))
        if 0.5 * vf1 + 0.5 * vauc > best_score:
            best_score = 0.5 * vf1 + 0.5 * vauc
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    return best_state, scalers, means


def save_v3_bundle(
    bundle_dir: Path,
    multimodal_model: NeuralEnsemblePredictor,
    text_only_model: TextOnlyEnsemblePredictor,
    manifest: dict,
) -> Path:
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(multimodal_model, bundle_dir / "multimodal_ensemble.pkl")
    joblib.dump(text_only_model, bundle_dir / "text_only_ensemble.pkl")
    manifest = dict(manifest)
    manifest.setdefault("saved_at_utc", datetime.now(timezone.utc).isoformat())
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def load_v3_bundle(
    bundle_dir: Path,
) -> tuple[NeuralEnsemblePredictor, TextOnlyEnsemblePredictor, dict]:
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    mm_path = bundle_dir / "multimodal_ensemble.pkl"
    txt_path = bundle_dir / "text_only_ensemble.pkl"
    for p in (manifest_path, mm_path, txt_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required v3 bundle artifact: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("model_version")) != MODEL_V3_VERSION:
        raise ValueError(
            f"Mismatched v3 model_version: expected {MODEL_V3_VERSION!r}, got {manifest.get('model_version')!r}"
        )
    expected_dim = TEXT_EMBEDDING_DIM + TEXT_LOGITS_DIM + NLI_FEATURE_DIM + CLIP_EMBEDDING_DIM + CROSS_MODAL_DIM
    if int(manifest.get("feature_dim", -1)) != expected_dim:
        raise ValueError(
            f"Mismatched v3 feature_dim: expected {expected_dim}, got {manifest.get('feature_dim')!r}"
        )
    expected_labels = {str(k): v for k, v in LABEL_MAPPING.items()}
    if dict(manifest.get("label_mapping", {})) != expected_labels:
        raise ValueError(f"Unexpected v3 label_mapping: {manifest.get('label_mapping')!r}")
    if list(manifest.get("feature_order", [])) != ["text", "nli", "image", "xmodal"]:
        raise ValueError(f"Unexpected v3 feature_order: {manifest.get('feature_order')!r}")

    mm_model = joblib.load(mm_path)
    txt_model = joblib.load(txt_path)
    if list(mm_model.classes_) != [LABEL_FAKE, LABEL_REAL]:
        raise ValueError(f"Unexpected v3 multimodal classes_: {mm_model.classes_}")
    if list(txt_model.classes_) != [LABEL_FAKE, LABEL_REAL]:
        raise ValueError(f"Unexpected v3 text-only classes_: {txt_model.classes_}")
    return mm_model, txt_model, manifest
