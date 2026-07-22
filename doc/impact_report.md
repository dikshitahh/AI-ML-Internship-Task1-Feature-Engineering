# Impact Report on Advanced Feature Engineering

## Objective

The objective of this project was to evaluate the effect of advanced feature engineering techniques on the performance of a Logistic Regression model using the Breast Cancer Wisconsin dataset.

## Baseline Model

A Logistic Regression model was initially trained using the original dataset without any additional feature engineering. This established a benchmark for comparison.

### Evaluation Metrics

- Accuracy
- Classification Report
- Confusion Matrix

The baseline model achieved high classification accuracy due to the quality of the dataset.

## Polynomial Features

Polynomial Features of degree 2 were generated using Scikit-Learn's `PolynomialFeatures`.

### Impact

- Increased the number of input features.
- Captured non-linear relationships.
- Created interaction terms automatically.
- Improved the model's ability to learn complex feature relationships.

### Advantages

- Better representation of complex patterns.
- Improved predictive performance.

### Limitations

- Increased computational cost.
- Reduced model interpretability because of the larger feature space.

## Interaction Terms

Interaction terms were automatically generated as part of Polynomial Features.

### Impact

Interaction terms allowed the model to learn relationships between pairs of numerical features that were not present in the original dataset.

This contributed to improved classification performance.

## Log Transformation

A logarithmic transformation (`log1p`) was applied to numerical features.

### Impact

- Reduced skewness.
- Compressed large numerical values.
- Improved numerical stability.

The transformation produced competitive model performance while preserving the information contained in the dataset.

## Performance Comparison

Three models were compared:

- Baseline Logistic Regression
- Logistic Regression with Polynomial Features
- Logistic Regression with Log Transformation

Polynomial Features generally produced the best performance by capturing additional feature interactions, while Log Transformation improved the numerical distribution of the features.

## Conclusion

Advanced feature engineering significantly enhanced the learning capability of the machine learning model.
Polynomial Features and Interaction Terms introduced additional information that improved prediction quality, while Log Transformation improved feature scaling and numerical stability.
Overall, feature engineering proved to be an essential step in building an effective machine learning pipeline.
