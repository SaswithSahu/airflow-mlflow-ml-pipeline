from app.core.logger import get_logger
from app.config import settings
import pandas as pd
import os

logger = get_logger("preprocessing")

def preprocess_data(input_path: str, output_path: str) -> None:
    """
    Preprocess the raw data and save the cleaned data to the specified output path.

    Args:
        input_path (str): Path to the raw data file.
        output_path (str): Path to save the preprocessed data file.

    Returns:
        None
    """
    try:
        logger.info(f"Starting data preprocessing. Input: {input_path}, Output: {output_path}")
        
        # Load raw data
        df = pd.read_csv(input_path)
        logger.info(f"Loaded raw data with shape: {df.shape}")
        # Example preprocessing steps (these should be customized based on your dataset)
        df.dropna(inplace=True)  # Remove missing values
        logger.info("Removed missing values.")

        # Save preprocessed data
        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))
        df.to_csv(output_path, index=False)
        logger.info(f"Preprocessed data saved to: {output_path}")
    except Exception as e:
        logger.error(f"Error during data preprocessing: {e}")
        raise
    
if __name__ == "__main__":
    # Example usage
    raw_data_path = os.path.join(settings.BASE_DIR, "data", "raw", "raw.csv")
    preprocessed_data_path = os.path.join(settings.BASE_DIR, "data", "preprocessed", "dataset_preprocessed.csv")
    preprocess_data(raw_data_path, preprocessed_data_path)