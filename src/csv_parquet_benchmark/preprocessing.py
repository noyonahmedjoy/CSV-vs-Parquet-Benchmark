from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numerical: list[str], categorical: list[str], scale_numerical: bool) -> ColumnTransformer:
    numerical_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numerical:
        numerical_steps.append(("scale", StandardScaler()))
    transformers = []
    if numerical:
        transformers.append(("numerical", Pipeline(numerical_steps), numerical))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    return ColumnTransformer(transformers, remainder="drop")
