# AI-ML-Internship-Task1-Feature-Engineering

# Advanced Feature Engineering using the Breast Cancer Wisconsin Dataset

## Project Overview

This project demonstrates the application of advanced feature engineering techniques to improve the performance of a machine learning classification model. The Breast Cancer Wisconsin dataset from Scikit-Learn is used to classify tumors as malignant or benign.

The project compares a baseline Logistic Regression model with models trained on engineered features to analyze the impact of feature transformations on prediction accuracy and model interpretability.

## Dataset

- Dataset Name: Breast Cancer Wisconsin Dataset
- Source: Scikit-Learn Built-in Dataset
- Samples: 569
- Features: 30 Numerical Features
- Target Classes:
  - Malignant (0)
  - Benign (1)

## Project Objectives

- Load and explore the dataset.
- Perform data preprocessing.
- Train a baseline Logistic Regression model.
- Apply advanced feature engineering techniques:
  - Polynomial Features
  - Interaction Terms
  - Log Transformation
- Compare model performance before and after feature engineering.
- Analyze the impact of feature engineering on accuracy and interpretability.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Google Colab / Jupyter Notebook

## Feature Engineering Techniques Used

- Polynomial Feature Generation
- Interaction Terms
- Log Transformation (`log1p`)
- Logistic Regression Classification

## Results

The baseline model and engineered models were evaluated using:

- Accuracy
- Classification Report
- Confusion Matrix

Feature engineering improved the model's ability to capture complex relationships among the numerical features while maintaining strong classification performance.
