# Feature Engineering Pipeline

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

# Load dataset
cancer = load_breast_cancer()

X = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)

# Create Feature Engineering Pipeline
pipeline = Pipeline([
    ("log_transform", FunctionTransformer(np.log1p)),
    ("polynomial_features", PolynomialFeatures(
        degree=2,
        include_bias=False
    ))
])

# Transform Features
X_transformed = pipeline.fit_transform(X)
print("Original Shape :", X.shape)
print("Transformed Shape :", X_transformed.shape)
