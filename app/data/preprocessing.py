from app.core.logger import get_logger
from app.config import settings

import pandas as pd
import os
import gdown
import traceback

logger = get_logger("preprocessing")


# =========================
# DOWNLOAD DATA
# =========================
def download_data(file_url: str, output_path: str) -> None:
    """
    Download dataset from Google Drive.

    Args:
        file_url (str): Google Drive file URL
        output_path (str): Local output path

    Returns:
        None
    """

    try:
        logger.info("Starting dataset download...")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        gdown.download(file_url, output_path, quiet=False)

        logger.info(f"Dataset downloaded successfully: {output_path}")

    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.error(traceback.format_exc())
        raise


# =========================
# PREPROCESS DATA
# =========================
def preprocess_data(input_path: str, output_path: str) -> None:
    """
    Preprocess the raw data and save cleaned data.

    Args:
        input_path (str): Path to raw dataset
        output_path (str): Path to save processed dataset

    Returns:
        None
    """

    try:
        logger.info(
            f"Starting preprocessing. Input: {input_path}, Output: {output_path}"
        )

        # Validate input file
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Load data
        df = pd.read_csv(input_path)

        logger.info(f"Loaded dataset shape: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")

        # =========================
        # BASIC CLEANING
        # =========================
        df.dropna(inplace=True)

        logger.info("Removed missing values")

        # Remove duplicates
        before_duplicates = len(df)

        df.drop_duplicates(inplace=True)

        removed_duplicates = before_duplicates - len(df)

        logger.info(f"Removed duplicate rows: {removed_duplicates}")

        # =========================
        # SAVE PROCESSED DATA
        # =========================
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        df.to_csv(output_path, index=False)

        logger.info(f"Preprocessed dataset saved: {output_path}")

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        logger.error(traceback.format_exc())
        raise


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    GOOGLE_DRIVE_URL = (
        "https://drive.google.com/file/d/"
        "1e3TZzM8g7gP6DZtIFszbY5VAv5U3unhE/view?usp=sharing"
    )

    raw_data_path = os.path.join(
        settings.BASE_DIR,
        "data",
        "raw",
        "raw.csv"
    )

    preprocessed_data_path = os.path.join(
        settings.BASE_DIR,
        "data",
        "preprocessed",
        "dataset_preprocessed.csv"
    )

    # Step 1 → Download data
    download_data(
        file_url=GOOGLE_DRIVE_URL,
        output_path=raw_data_path
    )

    # Step 2 → Preprocess data
    preprocess_data(
        input_path=raw_data_path,
        output_path=preprocessed_data_path
    )