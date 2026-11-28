"""NLI fact-plausibility cross-encoder using FEVER/MNLI-trained DeBERTa-v3-small."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.constants import MAX_TEXT_LENGTH, NLI_FEATURE_DIM, NLI_MODEL_NAME
from src.inference.preprocessing import normalize_text
from src.models.text_encoder import _load_from_pretrained_local_first


NLI_HYPOTHESES = (
    "This headline is credible, realistic, and scientifically plausible.",
    "This headline is satirical, parodic, misleading, or fabricated fake news.",
    "This headline is false, absurd, impossible, or a conspiracy hoax.",
)


class NliPlausibilityEncoder:
    """Extracts 12-dim NLI fact-plausibility logits & margins per headline."""

    def __init__(
        self,
        model_name: str = NLI_MODEL_NAME,
        max_length: int = MAX_TEXT_LENGTH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_name = str(model_name)
        self.max_length = int(max_length)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = _load_from_pretrained_local_first(AutoTokenizer, self.model_name)
        self.model = _load_from_pretrained_local_first(
            AutoModelForSequenceClassification, self.model_name
        ).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Verify label order in cross-encoder/nli-deberta-v3-small:
        # {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.contra_idx = next(k for k, v in id2label.items() if "contradiction" in v)
        self.entail_idx = next(k for k, v in id2label.items() if "entailment" in v)
        self.neutral_idx = next(k for k, v in id2label.items() if "neutral" in v)

    def encode(self, texts: Sequence[object], batch_size: int = 64) -> np.ndarray:
        """Return (N, 12) NLI plausibility features:
        9 raw logits (3 hypotheses x 3 NLI classes) + 3 directional credibility margins.
        """
        cleaned = [normalize_text(t) for t in texts]
        n = len(cleaned)
        if n == 0:
            return np.empty((0, NLI_FEATURE_DIM), dtype=np.float32)

        order = sorted(range(n), key=lambda idx: len(cleaned[idx])) if n > 1 else [0]
        hyp_logits: list[np.ndarray] = []
        with torch.inference_mode():
            for hyp in NLI_HYPOTHESES:
                mat = np.empty((n, 3), dtype=np.float32)
                for start in range(0, n, batch_size):
                    batch_indices = order[start : start + batch_size]
                    batch_texts = [cleaned[i] for i in batch_indices]
                    enc = self.tokenizer(
                        batch_texts,
                        [hyp] * len(batch_texts),
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    logits = self.model(**enc).logits.cpu().numpy().astype(np.float32)
                    # Reorder columns deterministically to [contradiction, entailment, neutral]
                    ordered = logits[:, [self.contra_idx, self.entail_idx, self.neutral_idx]]
                    for local_idx, orig_idx in enumerate(batch_indices):
                        mat[orig_idx] = ordered[local_idx]
                hyp_logits.append(mat)

        # hyp_logits[0] = factual real news; [1] = satire/fake; [2] = impossible/conspiracy
        raw_9 = np.concatenate(hyp_logits, axis=1)  # (N, 9)

        # Softmax probabilities for margin features
        def _softmax(x: np.ndarray) -> np.ndarray:
            ex = np.exp(x - np.max(x, axis=1, keepdims=True))
            return ex / np.sum(ex, axis=1, keepdims=True)

        p0 = _softmax(hyp_logits[0])
        p1 = _softmax(hyp_logits[1])
        p2 = _softmax(hyp_logits[2])

        # Margin 1: factual non-contradiction vs satire/fake non-contradiction
        m_fact_vs_fake = (hyp_logits[1][:, 0] - hyp_logits[0][:, 0]).reshape(-1, 1)
        # Margin 2: factual entailment+neutral minus impossible entailment+neutral
        m_fact_vs_imp = (
            (1.0 - p0[:, 0]) - (1.0 - p2[:, 0])
        ).reshape(-1, 1)
        # Margin 3: direct probability of factual plausibility (higher = more believable)
        m_credibility = (
            (1.0 - p0[:, 0]) * 0.5 + p1[:, 0] * 0.25 + p2[:, 0] * 0.25
        ).reshape(-1, 1)

        out = np.concatenate([raw_9, m_fact_vs_fake, m_fact_vs_imp, m_credibility], axis=1).astype(np.float32)
        return out

    @staticmethod
    def interpret_scores(nli_vec: np.ndarray) -> dict:
        """Convert a single 12-dim NLI vector into interpretable diagnostic scores."""
        v = np.asarray(nli_vec, dtype=np.float32).reshape(-1)
        return {
            "factual_contradiction_logit": float(v[0]),
            "satire_fake_contradiction_logit": float(v[3]),
            "impossible_claim_contradiction_logit": float(v[6]),
            "credibility_score": float(v[11]),
        }
