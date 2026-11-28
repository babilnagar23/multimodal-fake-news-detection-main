"""Project-wide constants, label mappings, and model artifact paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_DIR = PROJECT_ROOT / "data" / "images"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

TRAIN_CSV = DATA_PROCESSED_DIR / "train_20k.csv"
VAL_CSV = DATA_PROCESSED_DIR / "validation_10k.csv"
TEST_CSV = DATA_PROCESSED_DIR / "test_10k.csv"
LEGACY_IMAGE_CSV = DATA_PROCESSED_DIR / "image_train_1889.csv"
LEGACY_MODEL_PATH = MODELS_DIR / "corrected_text_image_domain_model.pkl"

DISTILBERT_BASE_NAME = "distilbert-base-uncased"
DISTILBERT_FINETUNED_DIR = MODELS_DIR / "distilbert_fake_news"
ROBERTA_BASE_NAME = "roberta-base"
ROBERTA_FINETUNED_DIR = MODELS_DIR / "roberta_fake_news"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

MODEL_V2_DIR = MODELS_DIR / "multimodal_news_detector_v2"
MODEL_V2_VERSION = "2.0.0"

MODEL_V3_DIR = MODELS_DIR / "multimodal_news_detector_v3"
MODEL_V3_VERSION = "3.0.0"

# Canonical Fakeddit 2_way_label convention verified across train/val/test and 6_way_label:
# 0 = Fake (6_way_label in {1,2,3,4,5}), 1 = Real / True (6_way_label == 0).
LABEL_FAKE = 0
LABEL_REAL = 1
LABEL_MAPPING = {
    LABEL_FAKE: "Fake",
    LABEL_REAL: "Real",
}
NAME_TO_LABEL = {v: k for k, v in LABEL_MAPPING.items()}

MAX_TEXT_LENGTH = 128
MAX_RAW_TEXT_CHARS = 10000
CLIP_MAX_TEXT_LENGTH = 77

TEXT_EMBEDDING_DIM = 768
TEXT_LOGITS_DIM = 2
NLI_FEATURE_DIM = 12
CLIP_EMBEDDING_DIM = 512
DOMAIN_FEATURE_DIM = 4
SIMILARITY_FEATURE_DIM = 1
CROSS_MODAL_DIM = 1025  # 512 (img*txt) + 512 (|img-txt|) + 1 (cos_sim)

IMAGE_HOSTING_DOMAINS = frozenset({
    "i.redd.it",
    "i.imgur.com",
    "imgur.com",
    "i.reddituploads.com",
    "v.redd.it",
})

NEWS_PUBLISHER_DOMAINS = frozenset({
    "reuters.com",
    "theguardian.com",
    "bbc.com",
    "bbc.co.uk",
    "washingtonpost.com",
    "cnn.com",
    "nytimes.com",
    "cbc.ca",
    "independent.co.uk",
    "foxnews.com",
})

DOMAIN_CATEGORIES = [
    "Image Hosting",
    "News Publisher",
    "Unknown",
    "other",
]

NEWS_SUBREDDITS = frozenset({
    "nottheonion",
    "upliftingnews",
    "neutralnews",
    "usnews",
    "usanews",
    "theonion",
    "satire",
    "waterfordwhispersnews",
    "savedyouaclick",
    "propagandaposters",
})

UNCERTAIN_FAKE_PROB_LOW = 0.35
UNCERTAIN_FAKE_PROB_HIGH = 0.65

RANDOM_SEED = 42
