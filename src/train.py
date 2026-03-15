from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from pathlib import Path
import pandas as pd
import argparse
import pickle

from logger import get_logger


def get_feature_names(df: pd.DataFrame, feature_type: str) -> list[str]:
    """Get numeric features
    :param df: input dataframe
    :param feature_type: str, type of feature ("num" or "cat")
    :return: list, names numeric features
    """

    if feature_type == "num":
        return df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    elif feature_type == "cat":
        return df.select_dtypes(include=["object", "category"]).columns.tolist()
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

def build_pipeline(model_type: str, numeric_features: list[str], categorial_features: list[str]) -> Pipeline:
    """Build pipeline with selected model type and features
    :param model_type: str, type of model ("extra_trees" or "sgd")
    :param numeric_features: list of numeric features
    :param categorial_features: list of categorial features
    :return: Pipeline
    """

    numeric_transformer = StandardScaler()
    categorial_transformer = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorial_transformer, categorial_features),
        ]
    )

    if model_type == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == "sgd":
        model = SGDRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    learn_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    return learn_pipeline


if __name__ == "__main__":
    logger = get_logger("[MODEL TRAINER]")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_input", type=Path, required=True)
    parser.add_argument("--model_out", type=Path, required=True)
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["extra_trees", "sgd"],
        default="extra_trees",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data_input)
    target_col = "Price"
    X, y = df.drop(columns=[target_col]), df[target_col]

    pipeline = build_pipeline(
        model_type=args.model_type,
        numeric_features=get_feature_names(X, "num"),
        categorial_features=get_feature_names(X, "cat"),
    )

    pipeline.fit(X, y)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(pipeline, f)

    logger.info(f"Model saved to {args.model_out}")
