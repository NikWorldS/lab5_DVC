from pathlib import Path
import pandas as pd
import argparse


from logger import get_logger


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean dataset from strange data, turning some bool columns to int.
    :param df: input dataframe.
    :return: cleaned dataframe.
    """

    # Удаление строк с пропусками
    df.dropna(axis=0, how="all", inplace=True)

    # Перевод пробега в float
    df['Mileage'] = (
        df['Mileage']
        .str.replace(" km", "")
        .str.replace(",", ".")
        .astype(float)
    )

    # Перевод флага "Leather interior" в int флаг
    df["Leather interior"] = (
            df["Leather interior"] == "Yes"
    ).astype(int)

    # Перевод "Whell" в int флаг
    df["Wheel"] = (df["Wheel"] == "Left wheel").astype(int)

    # Перевод "Levy" в int
    df["Levy"] = df["Levy"].str.replace("-", "0").astype(float)

    # Отсеивание строк по году
    suspicious_years = df[df["Prod. year"] < 1990]
    df = df.drop(suspicious_years.index)

    # Отсеивание по пробегу (слишком малый)
    suspicious_mileage = df[(df["Prod. year"] < 2020) & (df["Mileage"] < 1100)]
    df = df.drop(suspicious_mileage.index)
    # Отсеивание по пробегу (слишком большой)
    suspicious_mileage = df[(df["Mileage"] > 1e6)]
    df = df.drop(suspicious_mileage.index)

    # Отсеивание по цене (слишком малой)
    suspicious_price = df[df["Price"] < 5000]
    df = df.drop(suspicious_price.index)
    # Отсеивание по цене (слишком большой)
    suspicious_price = df[df["Price"] > 10000]
    df = df.drop(suspicious_price.index)

    return df


if __name__ == "__main__":
    logger = get_logger("[CLEAN DATA]")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_input", type=Path, required=True)
    parser.add_argument("--data_output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data_input)

    cleaned_df = clean_dataframe(df)

    args.data_output.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(args.data_output, index=False)

    logger.info(f"Cleaned data saved to {args.data_output}")
