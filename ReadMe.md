# Tweet Like Prediction Based on User Profile Embeddings

This repository contains the code for training and evaluating various machine learning models to predict whether a user will "like" a given tweet. The prediction is based on a user's historical like patterns.

## Conceptual Decisions & Methodology

The core of the project is to frame the like prediction task as a binary classification problem. A user's preference is captured through a profile vector, which is then compared against a potential tweet's content vector.

### 1. Feature Engineering

- **Tweet Embeddings**: All unique tweets in the dataset are converted into high-dimensional numerical vectors (embeddings) using the `mixedbread-ai/mxbai-embed-large-v1` sentence transformer model. This is performed only once for efficiency.
- **User Profile Vector**: A user's profile is modeled as a single vector representing their interests. This vector is calculated by taking the element-wise average of the embedding vectors of all tweets they have previously liked. This creates a semantic representation of the user's preferences.
- **Model Input**: The final feature vector for the classifier is the concatenation of the User Profile Vector and the Target Tweet Vector.

### 2. Dataset Construction

- **Positive Samples (label=1)**: For each "like" event in the dataset, a positive training sample is created by pairing the user's profile vector with the vector of the tweet they liked.
- **Negative Sampling (label=0)**: To provide contrastive examples, negative samples are generated. For each positive sample, a negative counterpart is created by pairing the same user's profile vector with the vector of a randomly selected tweet from the entire dataset. This teaches the model to distinguish between tweets that align with a user's profile and those that do not.

### 3. Model Evaluation

A comprehensive, scientific comparison of several standard classifiers is conducted to identify the most effective model for this task. The following models are trained and evaluated:

- Logistic Regression
- Linear SVM (using LinearSVC for performance)
- Multi-Layer Perceptron (MLP) with two different architectures (Small and Large)
- Random Forest
- LightGBM
- XGBoost

Evaluation is performed using standard classification metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

## Results

T### **Performance Comparison**

| Embedding-Model | Classifier | ROC-AUC | F1-Score | Precision | Recall | Accuracy | Training Time (s) | Inference Time (s) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| sentence-transformers/all-MiniLM-L6-v2 | Logistic Regression | 0.5093 | 0.5065 | 0.5056 | 0.5074 | 0.5057 | 49.01 | 0.110 |
| sentence-transformers/all-MiniLM-L6-v2 | Linear SVM | 0.5091 | 0.5068 | 0.5059 | 0.5078 | 0.5059 | 255.93 | 0.429 |
| sentence-transformers/all-MiniLM-L6-v2 | MLP (Small) | 0.8561 | 0.8122 | 0.8019 | 0.8228 | 0.8097 | 52.54 | 0.042 |
| sentence-transformers/all-MiniLM-L6-v2 | MLP (Large) | 0.8798 | 0.8281 | 0.8199 | 0.8365 | 0.8264 | 112.28 | 0.064 |
| sentence-transformers/all-MiniLM-L6-v2 | Random Forest | 0.7996 | 0.7292 | 0.7169 | 0.7420 | 0.7245 | 31.49 | 0.224 |
| sentence-transformers/all-MiniLM-L6-v2 | LightGBM | 0.7598 | 0.6967 | 0.6769 | 0.7177 | 0.6876 | 12.38 | 0.123 |
| sentence-transformers/all-MiniLM-L6-v2 | XGBoost | 0.8168 | 0.7385 | 0.7319 | 0.7453 | 0.7361 | 11.67 | 0.049 |
| mixedbread-ai/mxbai-embed-large-v1 | Logistic Regression | 0.5191 | 0.5125 | 0.5137 | 0.5114 | 0.5136 | 509.78 | 0.290 |
| mixedbread-ai/mxbai-embed-large-v1 | Linear SVM | 0.5190 | 0.5119 | 0.5134 | 0.5104 | 0.5133 | 1300.13 | 2.008 |
| mixedbread-ai/mxbai-embed-large-v1 | MLP (Small) | 0.8872 | 0.8340 | 0.8329 | 0.8351 | 0.8338 | 108.11 | 0.088 |
| mixedbread-ai/mxbai-embed-large-v1 | MLP (Large) | 0.8906 | 0.8373 | 0.8364 | 0.8381 | 0.8364 | 109.99 | 0.090 |
| mixedbread-ai/mxbai-embed-large-v1 | Random Forest | 0.8298 | 0.7570 | 0.7483 | 0.7659 | 0.7547 | 78.48 | 0.380 |
| mixedbread-ai/mxbai-embed-large-v1 | LightGBM | 0.7940 | 0.7238 | 0.7107 | 0.7374 | 0.7208 | 21.09 | 0.252 |
| mixedbread-ai/mxbai-embed-large-v1 | XGBoost | 0.8519 | 0.7766 | 0.7738 | 0.7794 | 0.7758 | 16.79 | 0.076 |


![Classifier Comparison Mixbread](classifier_comparison_mixbread.png)

![Classifier Comparison Sentence Transformer](classifier_comparisonsentence_all-MiniLM-L6-v2.png)

## Usage

### Prerequisites

Ensure the required Python libraries are installed:
```bash
pip install torch pandas sentence-transformers scikit-learn lightgbm xgboost matplotlib seaborn
```

### Data

Prepare your dataset as a pandas DataFrame containing at least `original_user_id` and `full_text` columns.

### Execution

Load your data into a DataFrame named `combined_df` and run the main script. The script will handle data preparation, model training, evaluation, and saving the best model.
