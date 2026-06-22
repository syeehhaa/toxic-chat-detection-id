# Toxic Chat Detection — Indonesian Online Game Chat

Error and robustness analysis of classical and transformer-based models for multi-class toxic chat detection in Indonesian online game chat (Roblox, Minecraft).

## Overview

This research compares four approaches for detecting toxic communication in Indonesian gaming chats:

- **Word TF-IDF + Linear SVM**
- **Character TF-IDF + Linear SVM**
- **IndoBERT**
- **IndoRoBERTa**

Models are evaluated under both **clean-text** and **noisy-text** conditions to measure not just accuracy, but robustness to real-world text perturbations (typos, character repetition, masking, slang).

## Dataset

- **Source:** Indonesian Chat Dataset — 10,702 chat messages from Roblox and Minecraft
- **After deduplication:** 10,119 samples
- **Classes:** `neutral`, `violence`, `racist`, `harassment`

| Label | Samples |
|---|---|
| Violence | 2,686 |
| Neutral | 2,679 |
| Racist | 2,442 |
| Harassment | 2,312 |

## Results

### Clean-text performance

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Word TF-IDF + SVM | 0.8315 | 0.8353 | 0.8324 |
| Char TF-IDF + SVM | 0.8270 | 0.8304 | 0.8276 |
| **IndoBERT** | **0.8607** | **0.8632** | **0.8607** |
| IndoRoBERTa | 0.8043 | 0.8068 | 0.8042 |

### Robustness under noisy text

| Model | Clean Macro-F1 | Noisy Macro-F1 | Macro-F1 Drop |
|---|---|---|---|
| Word TF-IDF + SVM | 0.8353 | 0.7767 | 0.0586 |
| **Char TF-IDF + SVM** | 0.8304 | 0.8017 | **0.0288** |
| IndoBERT | 0.8632 | 0.7976 | 0.0655 |
| IndoRoBERTa | 0.8068 | 0.7371 | 0.0696 |

**Key finding:** IndoBERT achieves the best classification performance on clean text, but Char TF-IDF + SVM is the most robust model under noisy, obfuscated text — common in real gaming chat.

## Methodology

1. Data collection (Roblox/Minecraft chat logs)
2. Preprocessing — lowercase, symbol removal, text normalization
3. Deduplication and label-consistency checking
4. Feature extraction (TF-IDF) / tokenization (for transformer models)
5. Model training and evaluation (clean + noisy scenarios)
6. Error analysis via confusion matrix

## Tech stack

- Python, Scikit-learn, PyTorch, HuggingFace Transformers
- Pandas, NumPy, Matplotlib
- Kaggle Notebook (2× NVIDIA Tesla T4 GPU)

## Repository structure

```
.
├── notebooks/      # Jupyter notebooks for EDA, training, evaluation
├── src/            # Reusable scripts (preprocessing, training, metrics)
├── reports/        # Full paper / write-up (PDF)
└── data/           # Dataset samples or links to data source
```

## Authors

Syaikha Amirah Zikrina, Dr. Ika Alfina, Evi Yulianti, Ph.D. — Faculty of Computer Science, Universitas Indonesia
