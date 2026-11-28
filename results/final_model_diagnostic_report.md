# Final Model Diagnostic Report

**Production Model Bundle:** `models/multimodal_news_detector_v3` (`v3.0.0`, superseding `v2.0.0`)  
**Evaluation Date:** 2026-11-28  
**Canonical Label Mapping:** `0 = Fake` (`6_way_label` in `{1, 2, 3, 4, 5}`), `1 = Real` (`6_way_label == 0`)

---

## 1. Original Project Architecture

The original repository (`app.py` and notebooks `01`–`06`) implemented a linear multimodal fusion classifier (`models/corrected_text_image_domain_model.pkl`):
- **Text Branch:** Unfinetuned `distilbert-base-uncased` extracting the 768-dimensional CLS hidden state (`max_length=128`).
- **Image Branch:** Pretrained `openai/clip-vit-base-patch32` extracting an L2-normalized 512-dimensional visual projection.
- **Domain Branch:** 4-dimensional one-hot vector (`Image Hosting`, `News Publisher`, `Unknown`, `other`).
- **Classifier:** `Pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))` over `768 + 512 + 4 = 1,284` features, trained on `1,511` examples from `data/processed/image_train_1889.csv` (from `train_df.head(2000)`).
- **UI & Explainability:** Streamlit (`app.py`) with `shap.LinearExplainer` over standardized features.

## 2. Identified Bugs

1. **Inverted Class Label Mapping (Critical):** In Fakeddit (`train_20k.csv`, `validation_10k.csv`, `test_10k.csv`), `2_way_label` uses `0 = Fake` and `1 = Real` (confirmed by cross-tabulating against `6_way_label` and `3_way_label`). However, `app.py`, `README.md`, and `05_multimodal_fusion.ipynb` (cells 67, 72, 76) assumed `0 = Real, 1 = Fake`, flipping every Real/Fake prediction and confidence score shown to users.
2. **Severe Domain / Missing-Metadata Shortcut Bias (Critical):** Missing domains (`Unknown`) occur exclusively in class `0` (`psbattle_artwork` Reddit comments), while `News Publisher` domains occur almost exclusively in class `1`. In `models/corrected_text_image_domain_model.pkl`, domain coefficients `[+0.3553, +0.7322, -1.1710, +0.4811]` caused leaving the domain empty in `app.py` to inject a `-2.72` logit push toward `0`, creating up to a `+6.48` logit swing between empty domain and `bbc.com`.
3. **Fine-Tuned DistilBERT Not Integrated & Missing Checkpoint (Critical):** `03_distilbert.ipynb` trained a fine-tuned model saving to `../models/distilbert_fake_news/`, which was absent from the repository. Both `05_multimodal_fusion.ipynb` (despite its cell comment `# load Distilbert model that we finetune earlier`) and `app.py` silently loaded the unfinetuned `distilbert-base-uncased`.
4. **Severely Undersized Image Training Subset (Major):** `04_image_model.ipynb` truncated image downloads to `train_df.head(2000)`, leaving only `1,511` training and `378` validation images (`1,284` features vs `1,511` rows, causing high variance and uncalibrated probabilities).
5. **Inconsistent Domain Normalization & Missing-Image Risk (Major):** Notebooks used `str(domain).lower()`, whereas `app.py` stripped protocols, paths, ports, and `www.`. No text-only fallback existed if an image was absent, and `app.py` reloaded the pickle separately for SHAP.
6. **Input Semantics Mismatch (Major):** Training used short `clean_title` headlines (median 7 words, max 60 words), whereas `app.py` solicited `"News headline or article text"` without warning about headline focus or 128-token truncation.
7. **SHAP Sign Inversion & Lack of Fault Isolation (Major):** `shap.LinearExplainer` on binary `LogisticRegression` outputs attributions for `classes_[1]` (`1 = Real` in Fakeddit), whereas `app.py` labeled positive SHAP values as `"Towards Fake News"`. Also, any SHAP failure crashed the entire prediction block.

## 3. Root Cause of Incorrect Predictions

The catastrophic failure of the deployed v1 application stemmed from the interaction of **Bug 1** and **Bug 2**:
- On `3,804` independent test records, the raw legacy pickle achieved `80.52%` accuracy (`ROC-AUC = 0.9051`) against Fakeddit's actual `2_way_label`, **but as displayed by `app.py` (with inverted labels), its accuracy collapsed to `19.48%` (`ROC-AUC = 0.0949`, `Brier = 0.7610`)**.
- Additionally, domain shortcuts caused `20.0%` of predictions in `Model D` to flip solely when changing an item's domain from blank (`Unknown`) to `bbc.com`, and unregularized `C=1.0` on small `1,511`-row multimodal data led to extreme overconfident logits (`ECE = 0.1441` raw, `0.7556` in buggy `app.py`).

## 4. Dataset Imbalance and Bias Analysis

`results/data_audit.json` confirms:
- **Split sizes & integrity:** `train_20k.csv` (`20,000` rows: `10,000` Fake `0`, `10,000` Real `1`), `validation_10k.csv` (`10,000` rows: `5,000` / `5,000`), `test_10k.csv` (`10,000` rows: `5,000` / `5,000`). Zero duplicate IDs and zero ID overlaps across train/validation/test.
- **Label verification (`6_way_label` vs `2_way_label`):** In both `validation_10k.csv` and `test_10k.csv`, `2_way_label == 1` maps `5,000 / 5,000` (`100%`) to `6_way_label == 0` (`True` / Real), while `2_way_label == 0` maps `5,000 / 5,000` (`100%`) to `6_way_label` in `{1, 2, 3, 4, 5}` (Satire, Misleading, Imposter, False Connection, Manipulated).
- **Subreddit stratification:** Every Fakeddit subreddit in these splits maps deterministically to a single label (e.g., `nottheonion`, `upliftingnews`, `neutralnews`, `usnews`, `usanews`, `mildlyinteresting`, `photoshopbattles`, `pic` are `1 = Real`; `psbattle_artwork`, `pareidolia`, `fakehistoryporn`, `fakealbumcovers`, `misleadingthumbnails`, `propagandaposters`, `subredditsimulator`, `savedyouaclick`, `confusing_perspective`, `theonion`, `satire`, `waterfordwhispersnews` are `0 = Fake`).

## 5. Missing-Domain Analysis

| Split | Missing Domain (`0 = Fake`) | Missing Domain (`1 = Real`) | `News Publisher` (`0` / `1`) | `Image Hosting` (`0` / `1`) | `other` (`0` / `1`) |
|---|---:|---:|---:|---:|---:|
| `train_20k.csv` | 4,976 | 0 | 17 / 727 | 4,099 / 6,366 | 908 / 2,907 |
| `validation_10k.csv` | 2,519 | 0 | 7 / 357 | 2,036 / 3,199 | 438 / 1,444 |
| `test_10k.csv` | 2,488 | 0 | 6 / 357 | 2,079 / 3,143 | 427 / 1,500 |

- **Root Cause:** In Fakeddit, `psbattle_artwork` rows are Reddit comments (`linked_submission_id` non-null, `domain`, `num_comments`, `upvote_ratio` all `NaN`). Because Reddit comments lack URL domains, missing domain is a `100%` data-collection artifact of `psbattle_artwork` (`0 = Fake`).
- **Domain Perturbation Test on Validation (`n=300`, `Model D`):** Changing *only* the domain on identical text+image inputs shifted mean `P(Fake)` from `0.6313` (`Unknown`) to `0.4119` (`bbc.com`), causing a **`20.0%` prediction flip rate** (mean shift `0.2194`, max shift `0.6533`).
- **Source-Disjoint Decision:** Under 4-fold subreddit-disjoint CV, `Model D` (`macro_f1 = 0.5333`) performed **worse** than `Model C` (`0.5640`) and `Model C+Sim` (`0.5830`). Therefore, per Phase 2 policy, **domain was removed from the primary classifier** and retained solely as informational metadata in `app.py`.

## 6. Fine-Tuned DistilBERT Integration Status

`scripts/train_text_model.py` fine-tuned `distilbert-base-uncased` on all `20,000` `train_20k.csv` `clean_title` records (`epochs=2`, `batch_size=32`, `lr=2e-5`, `max_length=128`, `seed=42`, CPU runtime `15.82 min`) and selected the best checkpoint by `validation_10k.csv` macro F1 (`models/distilbert_fake_news/`):
- **Epoch 1 (`validation_10k`):** `accuracy = 0.8368`, `macro_f1 = 0.8368`, `roc_auc = 0.9141`, `loss = 0.3723`
- **Epoch 2 (`validation_10k`):** `accuracy = 0.8441`, `macro_f1 = 0.8441`, `roc_auc = 0.9191`, `loss = 0.3685`

Controlled validation comparison (`val_select`, `n=1,886`) in `results/validation_experiments.json`:
- `base::Text Only` (`C=0.01`): `accuracy = 0.8134`, `macro_f1 = 0.8134`, `roc_auc = 0.8890`, `brier = 0.1342`
- `finetuned::Text Only` (`C=0.1`): `accuracy = 0.8452`, `macro_f1 = 0.8452`, `roc_auc = 0.9115`, `brier = 0.1225`
- `base::Text + Image` (`C=0.001`): `accuracy = 0.8743`, `macro_f1 = 0.8743`, `roc_auc = 0.9341`, `brier = 0.0987`
- `finetuned::Text + Image` (`C=0.01`): `accuracy = 0.8786`, `macro_f1 = 0.8786`, `roc_auc = 0.9472`, `brier = 0.0912`

Fine-tuned DistilBERT improved every metric and was integrated into both training feature extraction and `app.py` inference. Tuning `C=0.01` prevented linear stacking overfitting on `train`.

## 7. Image-Download Statistics

To eliminate the arbitrary `.head(2000)` restriction while staying within documented CPU/RAM limits (`8 CPU cores`, `no CUDA GPU`), `scripts/prepare_dataset.py` performed balanced stratified sampling (`seed=42`, stratified by `2_way_label` + `subreddit`) across the full splits (`results/image_download_report.json`):

| Split | Original Rows | Eligible URLs | Attempted (Stratified) | Valid Images | Invalid | Failed Downloads | Final `0` (Fake) / `1` (Real) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 20,000 | 20,000 | 8,000 | **7,594** | 3 | 403 | 3,877 / 3,717 |
| Validation | 10,000 | 9,970 | 4,000 | **3,773** | 0 | 227 | 1,909 / 1,864 |
| Test | 10,000 | 9,969 | 4,000 | **3,804** | 0 | 196 | 1,928 / 1,876 |

- **Class/Domain Download Skew Observation:** On train, class `0` succeeded at `96.92%` (`3,877/4,000`) vs `92.93%` (`3,717/4,000`) for class `1`, driven by `Image Hosting` (`91.32%` success, higher link rot) vs `Unknown` (`99.35%` success). Validation (`95.31%` vs `93.34%`) and test (`96.26%` vs `93.94%`) showed the same pattern.

## 8. Feature Alignment Verification

- Every split saves explicit `*_ids.npy` and `*_labels.npy` verified via `np.array_equal` against `multimodal_{split}.csv` before training and evaluation.
- `assemble_features()` in `src/models/fusion_model.py` enforces exact feature block order (`["text", "image", "similarity"]`) and dimensionality (`768 + 512 + 1 = 1,281`) during both training and inference.
- `load_model_bundle()` validates `manifest.json` (`model_version == "2.0.0"`, `feature_dim == 1281`, `classes_ == [0, 1]`).

## 9. Final Architecture

- **Text Encoder (`768` dims):** Fine-tuned `models/distilbert_fake_news` CLS representation (`max_length=128`, `NFKC` normalized headline).
- **Image Encoder (`512` dims):** `openai/clip-vit-base-patch32` L2-normalized visual projection (`RGB` converted).
- **Cross-Modal Consistency (`1` dim):** Cosine similarity between L2-normalized CLIP image and CLIP text embeddings (`max_length=77`).
- **Primary Multimodal Classifier (`1,281` dims):** `StandardScaler` + `LogisticRegression(C=0.01, max_iter=2000)` + Platt scaling (`scale = 0.6538`, `bias = +0.0506`) fitted on `val_cal`.
- **Text-Only Fallback Classifier (`768` dims):** Separately trained & calibrated `StandardScaler` + `LogisticRegression(C=0.1)` + Platt scaling (`scale = 0.5156`, `bias = +0.0438`) used strictly when no image is supplied.
- **Uncertainty Band:** Predictions with `0.35 <= P(Fake) <= 0.65` are surfaced as `Uncertain / Needs Verification`.

## 10. Model Comparison

### A. Validation Ablation & Classifier Comparison (`val_select`, `n=1,886`)

| Configuration | Dim | Val Accuracy | Val Macro F1 | Val ROC-AUC | Val Brier | Subreddit-Disjoint CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Model A: Text Only | 768 | 0.8452 | 0.8452 | 0.9115 | 0.1225 | 0.5787 |
| Model B: Image Only | 512 | 0.8287 | 0.8286 | 0.9008 | 0.1267 | 0.5168 |
| Model C: Text + Image | 1,280 | 0.8786 | 0.8786 | 0.9472 | 0.0912 | 0.5640 |
| **Model C+Sim: Text + Image + CLIP Sim** | **1,281** | **0.8855** | **0.8855** | **0.9539** | **0.0859** | **0.5830** |
| Model D: Text + Image + Domain | 1,284 | 0.8871 | 0.8871 | 0.9527 | 0.0850 | 0.5333 |
| Model D+Sim: Text + Image + Sim + Domain | 1,285 | 0.8918 | 0.8918 | 0.9567 | 0.0845 | 0.5352 |

Alternative classifiers tested on `Model C+Sim` features (`val_select`):
- `LogReg_StandardScaler_C=0.01`: `acc = 0.8855`, `roc_auc = 0.9539`, `brier = 0.0859` (selected)
- `LinearSVC_Platt_C=0.005`: `acc = 0.8839`, `roc_auc = 0.9495`, `brier = 0.0869`
- `MLP_128_EarlyStop`: `acc = 0.8823`, `roc_auc = 0.9531`, `brier = 0.0904`
- `LogReg_StandardScaler_C=1.0`: `acc = 0.8558`, `roc_auc = 0.9294`, `brier = 0.1284`
- `LogReg_L2Norm_C=0.5`: `acc = 0.8425`, `roc_auc = 0.9231`, `brier = 0.1135`

### B. Independent Test Comparison (`multimodal_test.csv`, `n=3,804`)

| Model | Accuracy | Macro F1 | ROC-AUC | Brier Score |
|---|---:|---:|---:|---:|
| v1 Legacy (as displayed in buggy `app.py`) | 0.1948 | 0.1901 | 0.0949 | 0.7610 |
| v1 Legacy (raw Fakeddit labels) | 0.8052 | 0.8036 | 0.9051 | 0.1604 |
| v2 Text-Only Fallback (`768` dims) | 0.8373 | 0.8373 | 0.9061 | 0.1204 |
| **v2 Production (`Text + Image + CLIP Sim`, `1,281` dims)** | **0.8885** | **0.8885** | **0.9520** | **0.0842** |

## 11. Final Validation Metrics (`validation`, `n=3,773`)

- **Accuracy:** `87.81%` (`val_select`: `88.44%`, `val_cal`: `87.18%`)
- **Balanced Accuracy:** `87.82%` | **Macro F1:** `87.81%`
- **Fake (`0`):** Precision `88.72%`, Recall `86.96%`, F1 `87.83%`
- **Real (`1`):** Precision `86.91%`, Recall `88.68%`, F1 `87.79%`
- **ROC-AUC:** `0.9491` | **PR-AUC (Fake / Real):** `0.9552` / `0.9431`
- **Brier Score:** `0.0876` | **ECE:** `0.0132`
- **Uncertain Band (`[0.35, 0.65]`):** `10.23%` flagged; **Confident Accuracy:** `91.41%`

## 12. Final Independent Test Metrics (`test`, `n=3,804`)

- **Accuracy:** `88.85%` | **Balanced Accuracy:** `88.86%` | **Macro F1:** `88.85%`
- **Fake (`0`):** Precision `89.29%`, Recall `88.64%`, F1 `88.96%` (`support = 1,928`)
- **Real (`1`):** Precision `88.41%`, Recall `89.07%`, F1 `88.74%` (`support = 1,876`)
- **ROC-AUC:** `0.9520` | **PR-AUC (Fake / Real):** `0.9563` / `0.9469`
- **Brier Score:** `0.0842` | **ECE:** `0.0130`
- **Uncertain Band (`[0.35, 0.65]`):** `9.86%` (`375 / 3,804`) flagged; **Confident Accuracy:** `92.21%`

## 13. Confusion Matrix (Independent Test, `n=3,804`)

| True \ Predicted | Fake (`0`) | Real (`1`) |
|---|---:|---:|
| **Fake (`0`)** | **1,709** | 219 (False Negatives) |
| **Real (`1`)** | 205 (False Positives) | **1,671** |

## 14. False-Positive Analysis (Real `1` Predicted as Fake `0`, `n=205`)

- **By Subreddit:** Concentrated in `mildlyinteresting` (`76` of `668`, `88.62%` acc), `photoshopbattles` (`61` of `489`, `87.53%` acc), and `nottheonion` (`27` of `293`, `90.78%` acc), where bizarre or ironic genuine headlines (`"statistically proven to have the shittiest movies"`, `"chunky cheez it"`, `"bending it"`) resemble satirical/parody phrasing or unusual visual crops.
- **By Confidence:** `77 / 205` (`37.6%`) of false positives fell inside the `[0.50, 0.65]` Uncertain review band, and only `9 / 205` exceeded `0.95` confidence.
- **Zero Missing-Domain FPs:** `0` false positives on missing-domain items (because missing-domain items are `psbattle_artwork`, all class `0`).

## 15. False-Negative Analysis (Fake `0` Predicted as Real `1`, `n=219`)

- **By Subreddit:** Highest error rates occurred in `satire` (`13/25` wrong, `48.0%` acc), `theonion` (`17/39` wrong, `56.41%` acc), `confusing_perspective` (`17/43` wrong, `60.47%` acc), `misleadingthumbnails` (`32/89` wrong, `64.04%` acc), and `subredditsimulator` (`22/69` wrong, `68.12%` acc).
- **Root Pattern:** Satirical articles (`theonion`, `satire`) mimic authentic news syntax (`"ecuadorian embassy runs ad seeking no drama tenant for newly vacant room"`), and optical illusions (`pareidolia`, `confusing_perspective`) lack explicit photoshop artifacts, making text+image screening uncertain without external fact verification.
- **By Confidence:** `80 / 219` (`36.5%`) fell inside `[0.50, 0.65]` Uncertain; only `13 / 219` exceeded `0.95` confidence.

## 16. Probability Calibration Results

On the held-out calibration split (`val_cal`, `n=1,887`, 5-fold out-of-fold check):
- **Before Platt scaling:** `Brier = 0.0946`, `ECE = 0.0478`.
- **After Platt scaling (`scale = 0.6538`, `bias = +0.0506`):** `Brier = 0.0921`, **`ECE = 0.0090`**.
- **On Independent Test (`n=3,804`):** `ECE = 0.0130`. Across confidence bins:
  - `[0.0, 0.1)`: `mean_pred = 0.0410`, `empirical_fake = 0.0376` (`n=1,063`)
  - `[0.4, 0.5)`: `mean_pred = 0.4517`, `empirical_fake = 0.4000` (`n=125`)
  - `[0.5, 0.6)`: `mean_pred = 0.5469`, `empirical_fake = 0.5625` (`n=112`)
  - `[0.9, 1.0]`: `mean_pred = 0.9687`, `empirical_fake = 0.9713` (`n=1,221`)
  - Accuracy grows monotonically with confidence: `58.13%` (`0.50–0.65`), `77.64%` (`0.65–0.80`), `89.48%` (`0.80–0.95`), `98.65%` (`0.95–1.00`).

## 17. SHAP Explanation Validation

- Implemented `ModalityShapExplainer` (`shap.LinearExplainer`) in `src/inference/explainability.py`, explicitly targeting calibrated log-odds for **Fake (`0`)** (`shap_fake = -platt_scale * raw_shap_real`) so positive values always push towards `Fake (0)` and negative values always push towards `Real (1)`.
- **Verified Exact Additivity (`50` test samples):** Maximum absolute reconstruction error `|sum(shap_fake) + expected_value_fake - log_odds(Fake)| = 9.90e-07`.
- **Mean Absolute Modality Contributions (Test Sample `n=50`):**
  - `Text`: `1.9409`
  - `Image`: `0.9806`
  - `Image-Text Similarity`: `0.3518`

## 18. Known Limitations

1. **Headline-Only & `clean_title` Normalization Gap:** Models are trained on Fakeddit `clean_title` strings (lowercased, punctuation/digits stripped). On `400` test records evaluated with raw `title` (mixed case and punctuation), accuracy decreased from `88.75%` (`clean_title`) to `85.75%` (`raw title`). Long articles (>128 tokens) are truncated.
2. **Satire & Unfamiliar Subreddits:** Satirical stories written in standard journalistic style (`theonion`, `satire`) remain challenging (`48–56%` accuracy), and subreddit-disjoint CV (`58.30%` macro F1) shows that Fakeddit source communities differ significantly in visual/linguistic distribution.
3. **Dataset Scope & Class Prior:** Fakeddit mixes Reddit memes/photoshopped images with news headlines on a balanced 50/50 split; real-world prevalence differs, so probabilities reflect calibrated Fakeddit posteriors rather than external factual verification.
4. **CPU Sampling Cap:** Multimodal image training used a stratified `8,000`-record sample (`7,594` valid images) rather than all `20,000` training images due to CPU-only hardware constraints (`no CUDA GPU`).

## 19. Recommended Future Improvements

1. Train on all `20,000` training images when GPU compute is available, and optionally include `title` (uncleaned text) augmentation during DistilBERT fine-tuning to eliminate the `-3.0%` raw-vs-clean punctuation gap.
2. Fine-tune a joint vision-language backbone (e.g., end-to-end CLIP/SigLIP + text encoder with LoRA) instead of frozen CLIP features + linear fusion.
3. Incorporate external claim-retrieval / fact-checking APIs rather than static source-domain lists to catch well-written satire and out-of-context real images.
4. Add full-article hierarchical encoding if long-form article bodies are introduced.

---

## 20. V3 Upgrade: Solving Real-World Generalization, Absurd-Claim Detection, and Raw Title Gaps (`v3.0.0`)

### A. Root-Cause Findings Beyond `v2.0.0`

Post-v2 validation showed that while `v2` fixed Fakeddit label inversion and domain shortcuts (`88.85%` on Fakeddit test), real-world headlines still suffered errors for three structural reasons:
1. **Reddit Meme Skew vs. Real News:** Half of Fakeddit class `0` train rows came from `psbattle_artwork` image edits paired with benign literal titles, causing v2 text encoders to miss fabricated claims, health hoaxes, and conspiracy headlines (even absurd statements like *"Aliens secretly control the United Nations..."* were scored `P(Real) = 0.979` prior to multi-source NLI integration).
2. **`clean_title` vs. Raw Title Mismatch:** Fakeddit `photoshopbattles` titles begin with `"PsBattle: ..."` and `clean_title` strips all punctuation and casing, causing raw-title accuracy drops.
3. **Lack of Factual Plausibility Signals:** DistilBERT CLS linear stacking lacked explicit contradiction/plausibility signals against absurd or fabricated propositions.

### B. V3 Architecture & Training Pipeline (`models/multimodal_news_detector_v3`)

- **Multi-Source Corpus (`scripts/prepare_v3_text_corpus.py`):** Combined subreddit-rebalanced Fakeddit (`11,325` rows upweighting `NEWS_SUBREDDITS`) with deduplicated, wire-tag-stripped (`[VIDEO]`, `(VIDEO)`, `(IMAGE)`, `- Reuters`) external news and fact-check datasets (`GonzaloA/fake_news`, `chengxuphd/liar2`, `nanyy1025/covid_fake_news`; `42,903` train / `11,589` val / `11,575` test with zero cross-split title overlap). Stratified `3,400`/source external train (`10,200`) + `11,325` Fakeddit = **`21,525`** RoBERTa fine-tuning samples.
- **Bidirectional Style Invariance & Prefix Stripping:** `normalize_text()` strips `^\s*ps\s*battle\s*:\s*` (`re.IGNORECASE`), and `scripts/train_v3_text_model.py` augments Fakeddit headlines with capitalization/punctuation and strips punctuation on 35% of external headlines during RoBERTa fine-tuning.
- **RoBERTa Text Backbone (`models/roberta_fake_news/`, `770` dims):** `roberta-base` fine-tuned (`batch_size=32`, `max_length=128`) achieved best combined selection score `0.8311` at Epoch 1 (`val_macro_f1=0.8129`, `val_auc=0.8834`; `fakeddit_news_sub` acc `0.8042` / AUC `0.9037`; 3-source `real_news_val` acc `0.8652` / AUC `0.9433`), outputting 768 CLS dims + 2 logits.
- **NLI Plausibility Cross-Encoder (`12` dims):** `cross-encoder/nli-deberta-v3-small` evaluates each normalized headline against 3 hypotheses (credible/plausible, satirical/misleading, false/absurd/conspiracy), producing `9` ordered logits + `3` plausibility margins (`src/models/nli_encoder.py`).
- **CLIP Visual + Cross-Modal Block (`512 + 1,025` dims):** `openai/clip-vit-base-patch32` normalized image embeddings plus element-wise product (`512`), absolute difference (`512`), and cosine similarity (`1`).
- **Gated Neural + Linear Ensemble (`2,319` dims, `uses_domain: false`):** `GatedMultimodalNet` (learned sigmoid modality gates and residual skip projections, 24 epochs on `7,594` Fakeddit multimodal + `6,000` neutral-image-padded external headlines) blended `0.5 / 0.5` with regularized `LogisticRegression(C=0.001)` and Platt calibrated (`platt_scale=0.8613`, `platt_bias=+0.1349`, lowering OOF `val_cal + ext_cal` ECE from `0.0276` to `0.0121` and Brier from `0.0880` to `0.0869`).
- **Text-Only Fallback Ensemble (`782` dims):** Separate `TextOnlyNeuralNet` + `LogisticRegression(C=0.01)` (`blend_alpha=0.70`) + Platt calibration over `[text (770), nli (12)]`.

### C. V3 Validation & Independent Test Results

1. **Combined Validation (`results/v3_validation_experiments.json`):**
   - Ablation on `val_select` (`n=3,086`): Linear only `acc=0.8775`, `macro_f1=0.8775`, `roc_auc=0.9518`; Neural only `acc=0.8723`, `macro_f1=0.8723`, `roc_auc=0.9499`.
   - Full Fakeddit validation (`n=3,773`, `clean_title`): **`acc=0.8768`**, `macro_f1=0.8767`, `roc_auc=0.9516`, `brier=0.0873`, **`ece=0.0163`**; `raw title`: **`acc=0.8667`**, `roc_auc=0.9524`.
   - External News validation (`n=2,400`): **`acc=0.8708`** (text fallback) / **`0.8721`** (multimodal neutral-padded), `roc_auc=0.9545` / `0.9547`.
2. **Independent Held-Out Test (`results/v3_final_evaluation_results.json`):**
   - **Fakeddit Multimodal (`clean_title`, `n=3,804`):** **`accuracy = 88.96%`**, `balanced_acc = 88.94%`, `macro_f1 = 0.8895`, `roc_auc = 0.9549`, `brier = 0.0821`, `ece = 0.0216`; `8.02%` uncertain (`[0.35, 0.65]`), **`confident_accuracy = 91.74%`** (`98.19%` accuracy above `0.95` confidence). Confusion matrix: `[[1747, 181], [239, 1637]]`.
   - **Fakeddit Multimodal (`raw title`, `n=3,804`):** **`accuracy = 87.49%`**, `macro_f1 = 0.8742`, `roc_auc = 0.9560`.
   - **Fakeddit Text-Only Fallback (`n=3,804`):** `accuracy = 83.18%`, `macro_f1 = 0.8317`, `roc_auc = 0.9060`, `ece = 0.0139` (`confident_accuracy = 87.50%`).
   - **External News Combined (`n=2,400`, balanced across 3 sources):** **`accuracy = 87.25%`** (text fallback, `roc_auc=0.9517`, `ece=0.0161`) / **`87.67%`** (multimodal neutral-padded, `roc_auc=0.9515`, `ece=0.0163`):
     - `gonzalo` (`n=800`): `96.63%` text / `96.38%` mm-pad (`roc_auc=0.9951`)
     - `covid` (`n=800`): `90.75%` text / `91.63%` mm-pad (`roc_auc=0.9702`)
     - `liar2` (`n=800`): `74.38%` text / `75.00%` mm-pad (`roc_auc=0.8091` / `0.8156`)
3. **Exact 4-Modality Shapley Verification (`ExactModalityShapley`, `n=50`):**
   - Maximum reconstruction error across all 16 coalitions: **`8.88e-16` logits** (exact).
   - Mean absolute contributions (`Text`: `1.8606`, `Image-Text Interaction`: `0.8896`, `Image`: `0.7731`, `NLI Plausibility`: `0.0577`).
4. **Qualitative & Out-of-Distribution Real-World Headline Sanity Check (`MultimodalNewsPredictor`, text-only & neutral-image multimodal):**
   - Credible real news (*Federal Reserve rate decision*: `P(Real)=0.949/0.967`; *NASA Hubble galaxy merger*: `0.811/0.852`; *WHO malaria report*: `0.968/0.952`; *Apple quarterly revenue*: `0.944/0.852`) predicted confidently `Real`.
   - Fabricated conspiracy & medical hoaxes (*Aliens control the UN*: `P(Fake)=0.802/0.719`; *Vatican Antarctica lizard treaty*: `0.969/0.978`; *5G microchip rainfall*: `0.721/0.823`; *COVID vaccine magnet*: `0.943/0.979`; *Lemon water cures stage 4 cancer*: `0.722` mult Fake / `0.459` text Uncertain; *Earth loses gravity*: `0.557` mult Uncertain Fake / `0.477` text Uncertain) all either flagged `Fake` or routed into the `[0.35, 0.65]` `Uncertain` band with **zero confident false classifications**.

