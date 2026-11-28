"""End-to-end prediction regression tests using held-out Fakeddit and real-world claims."""

from __future__ import annotations

import pandas as pd
import pytest

from src.constants import DATA_PROCESSED_DIR, MODEL_V3_DIR, MODEL_V3_VERSION
from src.inference.predictor import MultimodalNewsPredictor
from src.inference.preprocessing import InvalidImageError


@pytest.fixture(scope="module")
def predictor():
    if not (MODEL_V3_DIR / "manifest.json").is_file():
        pytest.skip("v3 model bundle not yet trained")
    return MultimodalNewsPredictor(MODEL_V3_DIR)


def test_multimodal_and_text_only_predictions_reproducible(predictor):
    test_csv = DATA_PROCESSED_DIR / "multimodal_test.csv"
    if not test_csv.is_file():
        pytest.skip("multimodal_test.csv not yet generated")
    df = pd.read_csv(test_csv)
    real_sample = df[df["2_way_label"] == 1].iloc[0]
    fake_sample = df[df["2_way_label"] == 0].iloc[0]

    for row in (real_sample, fake_sample):
        res1 = predictor.predict(row["clean_title"], image_source=row["image_path"], domain=row.get("domain", ""))
        res2 = predictor.predict(row["clean_title"], image_source=row["image_path"], domain=row.get("domain", ""))
        assert res1.mode == "multimodal"
        assert res1.predicted_class in (0, 1)
        assert res1.prob_fake + res1.prob_real == pytest.approx(1.0, abs=1e-6)
        assert res1.prob_fake == pytest.approx(res2.prob_fake, abs=1e-7)
        assert res1.shap_contributions is not None

        # Text-only fallback without image
        res_txt = predictor.predict(row["clean_title"], image_source=None, domain="")
        assert res_txt.mode == "text_only_fallback"
        assert res_txt.prob_fake + res_txt.prob_real == pytest.approx(1.0, abs=1e-6)


def test_domain_change_does_not_unreasonably_swing_predictions(predictor):
    test_csv = DATA_PROCESSED_DIR / "multimodal_test.csv"
    if not test_csv.is_file():
        pytest.skip("multimodal_test.csv not yet generated")
    df = pd.read_csv(test_csv)
    rows = df.head(5)

    for _, row in rows.iterrows():
        r_missing = predictor.predict(row["clean_title"], image_source=row["image_path"], domain="")
        r_bbc = predictor.predict(row["clean_title"], image_source=row["image_path"], domain="bbc.com")
        r_unseen = predictor.predict(row["clean_title"], image_source=row["image_path"], domain="unseen-blog.example")
        assert abs(r_missing.prob_fake - r_bbc.prob_fake) < 0.05
        assert abs(r_missing.prob_fake - r_unseen.prob_fake) < 0.05


def test_heldout_correctness_not_reversed(predictor):
    """Evaluate accuracy on a fixed held-out test slice to ensure labels are not inverted."""
    test_csv = DATA_PROCESSED_DIR / "multimodal_test.csv"
    if not test_csv.is_file():
        pytest.skip("multimodal_test.csv not yet generated")
    df = pd.read_csv(test_csv)
    subset = pd.concat([
        df[df["2_way_label"] == 0].head(20),
        df[df["2_way_label"] == 1].head(20),
    ])
    correct = 0
    for _, row in subset.iterrows():
        res = predictor.predict(row["clean_title"], image_source=row["image_path"], domain=row.get("domain", ""))
        if res.predicted_class == int(row["2_way_label"]):
            correct += 1
    acc = correct / len(subset)
    assert acc >= 0.70, f"Held-out sanity slice accuracy unexpectedly low ({acc:.2f}); check label alignment!"


def test_invalid_image_raises_error(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict("Breaking news headline", image_source=b"corrupt-bytes", domain="bbc.com")


def test_v3_nli_summary_and_real_world_sanity(predictor):
    assert predictor.model_version == MODEL_V3_VERSION
    real_res = predictor.predict("Federal Reserve holds benchmark interest rate steady amid cooling inflation")
    fake_res = predictor.predict("BREAKING: Secret Vatican treaty hands control of Antarctica to lizard people")
    assert real_res.nli_summary is not None
    assert "credibility_score" in real_res.nli_summary
    assert real_res.predicted_label == "Real"
    assert fake_res.predicted_label == "Fake"
    assert real_res.prob_real > 0.70
    assert fake_res.prob_fake > 0.70
    assert set(real_res.shap_contributions.keys()) == {"Text", "NLI Plausibility"}
