
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
import pickle
import json

from logger import get_logger


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

if __name__ == "__main__":
    logger = get_logger("[EVALUATE MODEL]")

    parser = argparse.ArgumentParser()
    parser.add_argument("--test_data", type=Path, required=True)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--metrics_out", type=Path, required=True)
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_data)
    target_col = "Price"
    X_t, y_t = test_df.drop(columns=[target_col]), test_df[target_col]

    with open(args.model_path, "rb") as f:
        pipeline = pickle.load(f)

    y_pred = pipeline.predict(X_t)
    rmse, mae, r2 = eval_metrics(y_t, y_pred)
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Metrics saved to {args.metrics_out}")
    logger.info(f"MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")