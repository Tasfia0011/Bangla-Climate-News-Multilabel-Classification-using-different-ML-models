# Analyzing Multiple Reporting Perspectives in Bangladeshi Climate News Using Multi-Label Classification

## Overview

Climate news can communicate several reporting perspectives at the same time: political influence, scientific evidence, statistical information, and source attribution. A single-label classifier may not capture this overlap.

This project investigates **multi-label classification of Bangladeshi climate news written in Bangla** using the Dhoroni dataset. It focuses on predicting four reporting perspectives jointly and compares traditional machine-learning approaches with a shared-encoder BanglaBERT model.

The project was developed by **Mubashshira Rahman Tasfia** and **Opika Ahmmed**.

## Research motivation and gap

The Dhoroni study introduced a multi-perspective Bengali climate-news dataset and reported BanglaBERT baselines for individual perspectives. Building on that work, this project explores joint prediction of four perspectives using a shared BanglaBERT encoder and task-specific outputs.

The main objectives are to:

1. Predict four climate-news reporting perspectives jointly.
2. Compare the joint BanglaBERT approach with traditional TF-IDF-based models.
3. Examine class imbalance and the effect of per-label threshold tuning.

## Dataset

The project uses the [Dhoroni dataset](https://huggingface.co/datasets/ciol-research/Dhoroni), containing **2,300 Bengali climate and environmental news records**.

The dataset contains ten reporting perspectives. This project selects four binary labels:

| Reporting perspective | Positive examples (Yes) | Share of dataset |
|---|---:|---:|
| Political Influence | 381 | 16.6% |
| Scientific Data Mentioned | 283 | 12.3% |
| Statistical Data Mentioned | 871 | 37.9% |
| Source Mentioned | 628 | 27.3% |

These are multi-label annotations, so the percentages do not sum to 100%. An article can have more than one positive label. For example, 591 records contain both statistical data and a source mention.

**Text input:** Article title and body are used for modelling; 10 records contain only a title. The text is truncated to a maximum of 512 tokens for BanglaBERT.

**Data split:** A multi-label stratified 70/15/15 split was used:

- Training: 1,610 records
- Validation: 345 records
- Test: 345 records

The dataset itself is not included in this repository. Please obtain it from its original source and follow its licence and usage conditions.

## Methodology

### 1. Preprocessing

- Cleaned the text and encoded the four binary labels as 0 and 1.
- Applied Unicode NFC normalization.
- Used a multi-label stratified train/validation/test split.
- Applied Bengali text normalization for the BanglaBERT branch.

### 2. Traditional machine-learning models

Character-level TF-IDF features were extracted using character n-grams of sizes 2–5, with up to 20,000 features.

The following traditional models were evaluated:

- Logistic Regression with balanced class weights
- Linear Support Vector Machine with balanced class weights
- Random Forest (200 trees, balanced class weights)
- Multinomial Naive Bayes

### 3. Joint BanglaBERT model

The neural model uses the pretrained [BanglaBERT](https://huggingface.co/csebuetnlp/banglabert) language model as a **shared encoder**.

The architecture:

1. Encodes the article text with BanglaBERT.
2. Combines the CLS representation and mean-pooled token representation.
3. Passes the shared representation to four task-specific output neurons.
4. Applies sigmoid probabilities to predict Political, Scientific, Statistical, and Source labels.

The model uses binary cross-entropy, AdamW, a batch size of 16, and trains for up to 10 epochs with early stopping. The maximum input length is 512 tokens.

### 4. Per-label threshold tuning

A default probability threshold of 0.5 can miss positive examples when labels are imbalanced. Therefore, a separate threshold was selected for each label by maximizing its F1 score on the validation set. The selected thresholds were then applied to the held-out test set.

Evaluation includes Macro F1, Micro F1, Exact Match Accuracy, Hamming Loss, AUC, and per-label precision, recall, and F1.

## Results

### Overall test Macro F1 comparison

| Model | Test Macro F1 |
|---|---:|
| Logistic Regression | **0.553** |
| Joint BanglaBERT (threshold-tuned) | **0.548** |
| Random Forest | 0.545 |
| Linear SVM | 0.503 |
| Multinomial Naive Bayes | 0.493 |
| Always-Yes baseline | 0.370 |

Logistic Regression achieved the highest overall test Macro F1 (0.553), with the joint BanglaBERT model close behind (0.548). The result suggests that traditional character-level TF-IDF features remain competitive for this dataset, while the shared BanglaBERT model provides a neural approach to joint prediction.

### Effect of threshold tuning

For the same BanglaBERT model, threshold tuning increased test Macro F1 from **0.398 to 0.548**.

This is an absolute improvement of 0.150 Macro F1. The comparison uses the default 0.5 threshold versus per-label thresholds selected on the validation set.

### BanglaBERT per-label test results

| Reporting perspective | Precision | Recall | F1 |
|---|---:|---:|---:|
| Political Influence | 0.39 | 0.65 | **0.48** |
| Scientific Data Mentioned | 0.31 | 0.60 | **0.41** |
| Statistical Data Mentioned | 0.65 | 0.78 | **0.71** |
| Source Mentioned | 0.49 | 0.76 | **0.59** |

Statistical data was the strongest-performing perspective, while scientific data was the most challenging. Threshold tuning improved recall, particularly for less frequent positive labels, although precision remained comparatively low for some perspectives.

### Comparison with the Dhoroni BanglaBERT baselines

The following table compares the per-perspective F1 scores reported for the Dhoroni BanglaBERT baseline with the joint BanglaBERT results from this project.

| Reporting perspective | Dhoroni BanglaBERT baseline F1 | Joint BanglaBERT F1 |
|---|---:|---:|
| Political Influence | 0.42 | **0.48** |
| Scientific Data | 0.35 | **0.41** |
| Statistical Data | 0.64 | **0.71** |
| Source Mentioned | 0.53 | **0.59** |

The joint BanglaBERT model achieved higher F1 scores across all four reporting perspectives in this comparison. This is encouraging evidence for the potential benefit of jointly learning multiple perspectives. As with any comparison across experiments, differences in preprocessing, input construction, splits, and evaluation protocols should be considered when interpreting the results.

## Key findings

- Joint prediction of four reporting perspectives is feasible on the Dhoroni dataset.
-The joint BanglaBERT model obtained higher per-label macro F1 than the reported Dhoroni BanglaBERT baselines on all four selected labels (0.668 vs. 0.455 for Political Influence, 0.642 vs. 0.465 for Scientific Data, 0.750 vs. 0.440 for Statistical Data and 0.687 vs. 0.480 for Source Mentioned). Because the encoder, training setup and possibly the data split differ, this improvement cannot be attributed to multi-label learning alone.
- Logistic Regression achieved a slightly higher overall test Macro F1 than threshold-tuned BanglaBERT.
- Per-label threshold tuning substantially improved BanglaBERT test Macro F1, from 0.398 to 0.548.
- Statistical data was the easiest perspective to identify, while scientific data was the most difficult.
- Class imbalance makes evaluation with Macro F1 and per-label metrics important; accuracy alone would not show the full picture.

## Limitations and future work

### Limitations

- The dataset is relatively small (2,300 records).
- Experiments use a single train/validation/test split.
- Article text is truncated at 512 tokens for BanglaBERT.
- The current experiments do not compare the joint model against separately trained BanglaBERT classifiers for each perspective.

### Future work

- Repeat experiments over multiple random or stratified splits.
- Explore longer-context models or text chunking.
- Compare joint multi-task learning directly with independently trained BanglaBERT classifiers.
- Investigate label co-occurrence and relationships between reporting perspectives.

## Repository structure

```text
Bangla-Climate-News-Multilabel-Classification/
├── README.md
├── requirements.txt
└── Dhoroni_Multilabel_Classification.ipynb
```

## Running the notebook

1. Clone the repository and open the notebook in Google Colab or Jupyter.
2. Download the Dhoroni dataset from its [Hugging Face dataset page](https://huggingface.co/datasets/ciol-research/Dhoroni).
3. Update the dataset path in the notebook to point to your downloaded copy.
4. Install the packages listed in `requirements.txt`.
5. Run the notebook cells in order. A GPU runtime is recommended for BanglaBERT training.

## References

1. G. Tsoumakas and I. Katakis, “Multi-label classification: An overview,” *International Journal of Data Warehousing and Mining*, 2007.
2. A. T. Wasi et al., “Dhoroni: Exploring Bengali climate change and environmental views with a multi-perspective news dataset and natural language processing,” arXiv:2410.17225, 2024.
3. D. Bhakta et al., “Supervised machine learning for multi-label classification of Bangla articles,” ICONCS, 2020.
4. K. M. Hasib et al., “Strategies for enhancing the performance of news article classification in Bangla,” *Engineering Applications of Artificial Intelligence*, 2023.
5. X. Liu et al., “Multi-task deep neural networks for natural language understanding,” ACL, 2019.
6. A. Bhattacharjee et al., “BanglaBERT: Language model pretraining and benchmarks,” Findings of NAACL, 2022.
