from sklearn.model_selection import train_test_split
from pathlib import Path
import argparse
import pandas as pd

from logger import get_logger


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """ Add new features to a dataframe, filtering by new features
    :param df: input dataframe
    :return: processed dataframe
    """

    # Перевод "Engine volume" в два разных столбца
    df[["Engine volume", "Turbo feature"]] = df["Engine volume"].str.split(" ", n=1, expand=True)
    df["Engine volume"] = df["Engine volume"].astype(float)
    df["Turbo feature"] = (df["Turbo feature"] == "Turbo").astype(int)

    # Расчёт годового пробега
    df["Yearly mileage"] = df["Mileage"] / (pd.Timestamp.now().year - df["Prod. year"])

    # Расчёт объёма одного цилиндра
    df["Cylinder volume"] = df["Engine volume"] / df["Cylinders"]

    # Отсеивание по объёму двигателя (слишком малый или большой)
    df = df[(df["Engine volume"] >= 0.6) & (df["Engine volume"] <= 4.0)]

    df = df.reset_index(drop=True)
    return df

def split_data(df: pd.DataFrame, test_size: float = 0.3) -> (pd.DataFrame, pd.DataFrame):
    """Split data into train and test files
    :param df: input dataframe
    :param test_size: float, size of test set
    :return: tuple of train and test dataframes
    """

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    return train_df, test_df


if __name__ == "__main__":
    logger = get_logger("[FEATURING DATA]")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_input", type=Path, required=True)
    parser.add_argument("--train_out", type=Path, required=True)
    parser.add_argument("--test_out", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data_input)

    featured_df = feature_engineering(df)

    train_df, test_df = split_data(featured_df, test_size=0.3)
    train_df.to_csv(args.train_out, index=False)
    test_df.to_csv(args.test_out, index=False)

    logger.info(f"Dataset was featured, trainset saved at {args.train_out}, testset saved at {args.test_out}")
