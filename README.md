# Multi-Label Classification of Bangladeshi Climate News

## Overview

This research project explores multi-label classification of Bangla climate-news headlines using the Dhoroni dataset. It examines whether a single news headline can be classified across multiple reporting-perspective dimensions.

The current notebook focuses on four binary annotation tasks:

- **Political Influence**
- **Scientific Data Mentioned**
- **Statistical Data Mentioned**
- **Source Mentioned**

The project includes exploratory data analysis, text cleaning and normalization, traditional machine-learning baselines, and a BanglaBERT-based neural model.

## Dataset

The experiments use the [Dhoroni dataset](https://huggingface.co/datasets/ciol-research/Dhoroni), which contains Bangladeshi climate-news annotations.

The notebook reads `dataset.csv` from a Kaggle dataset path. To run it elsewhere, download the dataset from its original source and update the data-loading path in the first notebook cell.

**Note:** The dataset is not included in this repository. Please follow the dataset's licence and usage conditions when accessing or redistributing it.

## Methodology

### 1. Exploratory data analysis and preprocessing

- Inspected dataset dimensions, columns, missing values, and annotation distributions.
- Cleaned whitespace and selected inconsistent annotation spellings.
- Removed the `dates` and `File` columns from the modelling dataframe.
- Used the article **Title** as the model input.
- Applied Unicode NFC normalization.
- Converted the four selected binary labels (`No` and `Yes`) to `0` and `1`.

### 2. Data splitting

The notebook uses a random split with `random_state=42`:

- 70% training
- 15% validation
- 15% testing

### 3. Traditional machine-learning baselines

Character-level TF-IDF features are extracted using `char_wb` n-grams (2–3), with a maximum of 50,000 features. The notebook trains and evaluates these baseline approaches:

- Logistic Regression with One-vs-Rest
- Linear Support Vector Machine with One-vs-Rest
- Random Forest with MultiOutputClassifier
- Multinomial Naive Bayes with One-vs-Rest

The notebook reports multi-label metrics including exact-match accuracy, Hamming loss, macro F1, micro F1, and per-label classification reports where implemented.

### 4. BanglaBERT model

The neural approach uses the pretrained [`csebuetnlp/banglabert`](https://huggingface.co/csebuetnlp/banglabert) model.

- Tokenizes normalized titles with a maximum sequence length of 32.
- Uses a shared BanglaBERT encoder and four separate binary classification heads.
- Uses `BCEWithLogitsLoss` with positive-class weights calculated from the training split.
- Trains with AdamW and a linear learning-rate scheduler.
- Uses a learning rate of `1e-5`, batch size of 16, and up to 10 epochs.
- Tracks validation loss, macro F1, and micro F1, retaining the model state with the best validation macro F1.

## Repository contents

```text
.
├── README.md
├── requirements.txt
└── cse427 (1)(1).ipynb
```

You may rename the notebook to a cleaner filename, such as `Dhoroni_Multilabel_Classification.ipynb`.

## How to run

### Option A: Google Colab

1. Open the notebook in Google Colab.
2. Make sure the Dhoroni dataset is available in your Kaggle environment or update the data-loading cell to point to your copy.
3. Install the dependencies listed in `requirements.txt` if they are not already available.
4. Run the notebook cells in order.
5. For BanglaBERT training, select a GPU runtime when available.

### Option B: Local environment

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the Dhoroni dataset from its source and update the dataset path in the notebook.
5. Open the notebook using Jupyter and run the cells in order.

## Evaluation

The notebook evaluates traditional baseline models on the validation split and tracks validation macro and micro F1 during BanglaBERT training. The test split is prepared in the notebook; a complete final test-set evaluation should be added before reporting test performance as a final result.

## Scope and current status

This repository documents the experiments implemented in the included notebook. The current notebook uses the article title as input and covers four binary annotation tasks. It should not be interpreted as a completed comparison of independent BanglaBERT models against a shared-encoder multi-task learning system unless those additional experiments and their results are added.

## Acknowledgements

- Dhoroni dataset: [ciol-research/Dhoroni](https://huggingface.co/datasets/ciol-research/Dhoroni)
- BanglaBERT: [csebuetnlp/banglabert](https://huggingface.co/csebuetnlp/banglabert)

