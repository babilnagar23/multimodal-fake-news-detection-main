"""Streamlit application for Multimodal Fake News Detection (v3)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.constants import LABEL_FAKE, MAX_TEXT_LENGTH, MODEL_V3_DIR
from src.inference.predictor import MultimodalNewsPredictor, PredictionResult
from src.inference.preprocessing import EmptyTextError, InvalidImageError


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="🔎",
    layout="centered",
)

# ---------------- SIMPLE UI STYLE ----------------

st.markdown("""
<style>
.main {
    max-width: 900px;
    padding-top: 2rem;
}
h1 {
    text-align: center;
    color: #1E293B;
}
.subtitle {
    text-align: center;
    color: #64748B;
    margin-bottom: 30px;
}
.stButton > button {
    width: 100%;
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
.result {
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING (NO LEGACY FALLBACK) ----------------

def _manifest_signature(bundle_dir: Path) -> tuple[str, int]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Required v3 model manifest not found at {manifest_path}. "
            "Run the v3 training pipeline before starting the application."
        )
    stat = manifest_path.stat()
    return (str(bundle_dir), int(stat.st_mtime_ns))


@st.cache_resource
def load_predictor(bundle_dir_str: str, manifest_mtime_ns: int) -> MultimodalNewsPredictor:
    del manifest_mtime_ns  # Used strictly for cache invalidation on model updates.
    return MultimodalNewsPredictor(Path(bundle_dir_str))


def get_predictor() -> MultimodalNewsPredictor:
    bundle_str, mtime_ns = _manifest_signature(MODEL_V3_DIR)
    return load_predictor(bundle_str, mtime_ns)


# ---------------- VERIFICATION & MITIGATION ----------------

def show_verification_guidance(result: PredictionResult) -> None:
    st.divider()
    st.subheader("🛡️ Verification & Mitigation")

    if result.status == "Uncertain":
        st.warning(
            "Model scores fall inside the uncertainty review band. "
            "Do not treat this result as a final determination; verify the claim independently."
        )
    elif result.predicted_class == LABEL_FAKE:
        st.warning(
            "The model classified this item as potentially fake. "
            "Do not share it until you verify the claim independently."
        )
    else:
        st.success(
            "The model classified this item as likely real, "
            "but independent verification is still recommended."
        )

    st.markdown("**Recommended actions:**")
    st.markdown("""
    1. Check whether the same claim appears in official primary sources.
    2. Compare the headline against multiple independent news outlets.
    3. Verify the original publication date, author, and surrounding context.
    4. Reverse-search the image to check for older, edited, or unrelated uses.
    5. Consult independent fact-checking organizations for important claims.
    """)

    st.info(
        "This tool is an automated screening assistant trained on multi-source headlines, images, and NLI plausibility cues. "
        "Model scores are statistical estimates, not independent proof that a story is true or false."
    )


# ---------------- MAIN INTERFACE ----------------

st.title("🔎 Fake News Detection")

st.markdown(
    '<p class="subtitle">Multimodal AI-powered news headline screening</p>',
    unsafe_allow_html=True,
)

st.markdown("### Enter News Details")

news_headline = st.text_area(
    "News headline",
    placeholder="Paste the short news headline here (trained on headlines up to 128 tokens)...",
    height=120,
)

st.caption(
    f"Input focus: This model is trained on short headlines (max {MAX_TEXT_LENGTH} tokens). "
    "Long articles will be truncated at 128 tokens."
)

uploaded_image = st.file_uploader(
    "Upload news image (optional — leave empty to use the validated text-only model)",
    type=["jpg", "jpeg", "png", "webp"],
)

domain_input = st.text_input(
    "Source domain (optional metadata)",
    placeholder="Example: bbc.com",
)

st.caption(
    "Source domain is shown as informational metadata. "
    "Missing or unfamiliar domains are not treated as proof of fake or real news."
)

analyze = st.button("Analyze News")

# ---------------- ANALYSIS ----------------

if analyze:
    if not news_headline or not news_headline.strip():
        st.warning("Please enter a news headline.")
    else:
        try:
            with st.spinner("Loading verified v2 model and analyzing inputs..."):
                predictor = get_predictor()
                image_payload = uploaded_image.getvalue() if uploaded_image is not None else None
                result = predictor.predict(
                    headline=news_headline,
                    image_source=image_payload,
                    domain=domain_input,
                )
                token_count = len(
                    predictor.text_encoder.tokenizer.encode(
                        result.cleaned_text, truncation=False
                    )
                )

            st.divider()
            st.subheader("Analysis Result")

            if result.status == "Uncertain":
                st.markdown(
                    """
                    <div class="result" style="background-color:#FEF3C7;">
                        <h2 style="color:#B45309;">⚖️ Uncertain / Needs Verification</h2>
                        <p style="color:#92400E;">
                            Model confidence is inside the review band. Independent verification is strongly advised.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif result.predicted_class == LABEL_FAKE:
                st.markdown(
                    """
                    <div class="result" style="background-color:#FEE2E2;">
                        <h2 style="color:#B91C1C;">⚠️ Potentially Fake News</h2>
                        <p style="color:#7F1D1D;">
                            Model classified this item as potentially fake.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result" style="background-color:#DCFCE7;">
                        <h2 style="color:#15803D;">✅ Likely Real News</h2>
                        <p style="color:#166534;">
                            Model classified this item as likely real.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("### Prediction Scores & Status")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Real News Score", f"{result.prob_real * 100:.2f}%")
            with col2:
                st.metric("Fake News Score", f"{result.prob_fake * 100:.2f}%")
            with col3:
                st.metric("Confidence Status", result.status)

            st.caption(
                f"Model v{result.model_version} | Mode: `{result.mode}` | "
                f"Active features: `{result.feature_dim}` dims | "
                f"Canonical mapping: `0 = Fake`, `1 = Real`"
            )

            if result.mode == "text_only_fallback":
                st.info(
                    "No image was uploaded, so the separately validated text-only fallback "
                    "classifier was used instead of substituting a placeholder image."
                )

            st.markdown("### Modality & Source Analysis")
            st.write(f"**Normalized headline ({token_count} tokens):** {result.cleaned_text}")
            if token_count > MAX_TEXT_LENGTH:
                st.warning(
                    f"Input contains {token_count} tokens; text beyond {MAX_TEXT_LENGTH} tokens was truncated."
                )

            if result.nli_summary is not None:
                st.write(
                    f"**NLI Factual Plausibility Score:** "
                    f"`{result.nli_summary['credibility_score'] * 100:.1f}%` "
                    f"(contradiction logits — plausible: `{result.nli_summary['factual_contradiction_logit']:+.2f}`, "
                    f"satire/fake: `{result.nli_summary['satire_fake_contradiction_logit']:+.2f}`, "
                    f"impossible/hoax: `{result.nli_summary['impossible_claim_contradiction_logit']:+.2f}`)"
                )

            if result.clip_similarity is not None:
                st.write(
                    f"**Image-Text Consistency (CLIP cosine similarity):** "
                    f"`{result.clip_similarity:+.4f}`"
                )
                st.caption(
                    "Note: Related images do not always literally depict a headline. "
                    "Low image-text similarity alone does not prove a story is fake."
                )

            uses_domain = bool(predictor.manifest.get("uses_domain", False))
            domain_role = "used by classifier" if uses_domain else "informational metadata only (excluded from classifier)"
            if result.normalized_domain:
                st.write(
                    f"**Source metadata:** `{result.normalized_domain}` "
                    f"(category: **{result.domain_category}**, {domain_role})"
                )
            else:
                st.write(f"**Source metadata:** Not provided (**Unknown**, {domain_role})")

            # ---------------- SHAP EXPLANATION DISPLAY ----------------
            st.divider()
            st.subheader("🤖 Explainable AI - Exact Modality Shapley Analysis")

            if result.shap_contributions is not None:
                st.write(
                    "Log-odds contribution of each active modality towards the **Fake (class 0)** score:"
                )
                shap_df = pd.DataFrame({
                    "Modality": list(result.shap_contributions.keys()),
                    "SHAP Contribution (towards Fake)": list(result.shap_contributions.values()),
                })
                st.bar_chart(shap_df.set_index("Modality"))

                for modality, value in result.shap_contributions.items():
                    if value > 0:
                        direction = "Towards Fake (0)"
                    elif value < 0:
                        direction = "Towards Real (1)"
                    else:
                        direction = "Neutral"
                    st.write(f"**{modality}:** {value:+.5f} — {direction}")

                st.caption(
                    "Positive SHAP values push towards Fake (class 0); negative values push towards Real (class 1). "
                    "These are log-odds attributions, not confidence percentages or proof of falsehood."
                )
            else:
                st.info(
                    f"SHAP explanation could not be generated ({result.shap_error}), "
                    "but the model prediction above remains valid."
                )

            show_verification_guidance(result)

        except EmptyTextError as exc:
            st.warning(str(exc))
        except InvalidImageError as exc:
            st.error(
                f"Uploaded image is invalid or unreadable: {exc}. "
                "Please upload a valid JPG, PNG, or WEBP image, or clear the upload to run text-only screening."
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as error:
            st.error("Prediction failed due to an unexpected runtime or model configuration error.")
            st.exception(error)
