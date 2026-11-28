## 📌 Project Overview

This project is a multimodal news-headline screening system (`v3.0.0`) that evaluates both visual-linguistic social news (Fakeddit) and real-world news/fact-check headlines using a gated neural-linear multimodal ensemble:

- **Text Semantic Branch (`770` dims):** Multi-domain fine-tuned RoBERTa (`models/roberta_fake_news/`, `roberta-base`) extracting 768-dim `[<s>]` representations plus 2 sequence-classifier logits (`max_length=128`), trained with bidirectional style-invariance augmentation and `PsBattle:` prefix stripping.
- **Fact-Plausibility NLI Branch (`12` dims):** Cross-encoder NLI (`cross-encoder/nli-deberta-v3-small`) scoring headlines against plausible, satirical/misleading, and absurd/impossible hypotheses (`9` logits + `3` credibility margins).
- **Image Branch (`512` dims):** Pretrained CLIP (`openai/clip-vit-base-patch32`) extracting 512-dimensional L2-normalized visual embeddings.
- **Cross-Modal Interaction (`1,025` dims):** Element-wise CLIP image-text product (`512`), absolute difference (`512`), and cosine similarity (`1`).
- **Multimodal Ensemble & Calibration (`2,319` dims):** Platt-calibrated blend (`blend_alpha=0.5`) of PyTorch `GatedMultimodalNet` (learned modality gates + cross-modal fusion) and regularized `LogisticRegression(C=0.001)`, with no domain shortcut bias.
- **Text-Only Fallback (`782` dims):** Separately trained & calibrated `TextOnlyNeuralNet` + `LogisticRegression` ensemble (`770 + 12`) invoked automatically when no image is supplied.
- **Explainable AI:** `ExactModalityShapley` (exact 16-coalition Shapley values over `Text`, `NLI Plausibility`, `Image`, and `Image-Text Interaction`, `max error = 8.88e-16` logits) aligned to the **Fake (`0`)** class (`+` pushes towards Fake, `-` pushes towards Real).

> **Canonical Fakeddit Label Mapping:** `0 = Fake` (`6_way_label` in `{1, 2, 3, 4, 5}`), `1 = Real` (`6_way_label == 0`).  
> Source domains are displayed as **informational metadata only** and are excluded from the primary classifier because missing domains in Fakeddit are a 100% `psbattle_artwork` data-collection artifact.

---

## 🏗️ Final Architecture (`v3.0.0`)

```mermaid
flowchart TD
    A[User Input] --> B[News Headline]
    A --> C[Optional News Image]
    A --> D[Optional Source Domain Metadata]

    B --> E[Fine-tuned RoBERTa-base]
    B --> NLI[NLI DeBERTa-v3-small Plausibility]
    C --> F[CLIP Image Encoder]
    B --> G[CLIP Text Encoder]

    E --> H[770 Text Features]
    NLI --> N12[12 Plausibility Features]
    F --> I[512 Image Features]
    F --> XM[Cross-Modal Product, AbsDiff, CosSim]
    G --> XM
    XM --> K[1025 Cross-Modal Features]

    H --> L[Block Assembly - 2319 Dims]
    N12 --> L
    I --> L
    K --> L

    L --> M[GatedMultimodalNet + LogReg Ensemble + Platt]
    H --> T[TextOnly Fallback Ensemble when no image]
    N12 --> T
    M --> O[Calibrated Prediction + Uncertain Band]
    T --> O
    M --> P[Exact 4-Modality Shapley Explainer]
    D --> Q[Informational Source Metadata]
```

---

## 📊 Key Evaluation Results

### A. Fakeddit Independent Test (`multimodal_test.csv`, `n = 3,804`)

| Model | Accuracy | Macro F1 | ROC-AUC | Brier Score |
|---|---:|---:|---:|---:|
| v1 Legacy (as displayed in buggy `app.py`) | 19.48% | 19.01% | 0.0949 | 0.7610 |
| v1 Legacy (raw Fakeddit labels) | 80.52% | 80.36% | 0.9051 | 0.1604 |
| v2 Text-Only Fallback (`768` dims) | 83.73% | 83.73% | 0.9061 | 0.1204 |
| v2 Production (`DistilBERT + CLIP`, `1,281` dims) | 88.85% | 88.85% | 0.9520 | 0.0842 |
| v3 Text-Only Fallback (`782` dims) | 83.18% | 83.17% | 0.9060 | 0.1221 |
| **v3 Production (`clean_title`, `2,319` dims)** | **88.96%** | **0.8895** | **0.9549** | **0.0821** |
| **v3 Production (`raw title`, `2,319` dims)** | **87.49%** | **0.8742** | **0.9560** | **0.0905** |

Outside the `[0.35, 0.65]` uncertainty review band (`8.02%` flagged as `Uncertain`), confident accuracy on the Fakeddit test set is **91.74%** (`ECE = 0.0216`).

### B. Multi-Source Real-World News & Fact-Check Test (`n = 2,400`)

| Source Split | Text-Only Fallback Acc | Multimodal Padded Acc | ROC-AUC (Text) |
|---|---:|---:|---:|
| `GonzaloA/fake_news` (n=800) | 96.63% | 96.38% | 0.9951 |
| `nanyy1025/covid_fake_news` (n=800) | 90.75% | 91.63% | 0.9702 |
| `chengxuphd/liar2` (n=800) | 74.38% | 75.00% | 0.8091 |
| **Combined External News (n=2,400)** | **87.25%** | **87.67%** | **0.9517** |

See [final_model_diagnostic_report.md](results/final_model_diagnostic_report.md) for the complete diagnosis, ablations, source-disjoint validation, calibration bins, and error analysis.

---

## 📂 Project Structure

```text
multimodal-fake-news-detection-main/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── constants.py
│   ├── data/
│   │   ├── prepare_data.py
│   │   ├── validate_data.py
│   │   └── image_download.py
│   ├── models/
│   │   ├── text_encoder.py
│   │   ├── nli_encoder.py
│   │   ├── image_encoder.py
│   │   ├── neural_fusion.py
│   │   └── fusion_model.py
│   ├── inference/
│   │   ├── preprocessing.py
│   │   ├── explainability.py
│   │   └── predictor.py
│   └── evaluation/
│       ├── metrics.py
│       └── error_analysis.py
├── scripts/
│   ├── prepare_dataset.py
│   ├── prepare_v3_text_corpus.py
│   ├── train_text_model.py
│   ├── train_v3_text_model.py
│   ├── extract_features.py
│   ├── extract_v3_features.py
│   ├── train_multimodal.py
│   ├── train_v3_multimodal.py
│   ├── evaluate_model.py
│   └── evaluate_v3_model.py
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_feature_extraction.py
│   ├── test_model.py
│   └── test_prediction.py
├── data/processed/
├── models/
│   ├── roberta_fake_news/
│   ├── multimodal_news_detector_v3/
│   ├── distilbert_fake_news/                  (v2 preserved)
│   ├── multimodal_news_detector_v2/           (v2 preserved)
│   └── corrected_text_image_domain_model.pkl  (legacy v1 preserved)
└── results/
    ├── final_model_diagnostic_report.md
    ├── v3_validation_experiments.json
    └── v3_final_evaluation_results.json
```

---

## ⚙️ Installation, Training, Testing, and Running

### 1. Create Environment and Install Dependencies (Python 3.11)

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. Reproducible v3 Training & Evaluation Pipeline

```powershell
.venv\Scripts\python.exe scripts/prepare_dataset.py --train-limit 8000 --val-limit 4000 --test-limit 4000
.venv\Scripts\python.exe scripts/prepare_v3_text_corpus.py
.venv\Scripts\python.exe scripts/train_v3_text_model.py --fakeddit-cap 10000 --external-per-source-cap 3400 --epochs 2 --batch-size 32
.venv\Scripts\python.exe scripts/extract_features.py --splits train validation test
.venv\Scripts\python.exe scripts/extract_v3_features.py
.venv\Scripts\python.exe scripts/train_v3_multimodal.py
.venv\Scripts\python.exe scripts/evaluate_v3_model.py
```

### 3. Run Automated Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 4. Run the Streamlit Application

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Open **http://localhost:8501** in your browser.
