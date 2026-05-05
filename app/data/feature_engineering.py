from app.core.logger import get_logger
from app.config import settings
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder,OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

logger = get_logger("feature_engineering")

def feature_engineering(input_path: str, output_path: str) -> None:
    """
    Perform feature engineering on the preprocessed data and save the transformed data to the specified output path.

    Args:
        input_path (str): Path to the preprocessed data file.
        output_path (str): Path to save the feature engineered data file.

    Returns:
        None
    """
    try:
        logger.info(f"Starting feature engineering. Input: {input_path}, Output: {output_path}")
        
        # Load preprocessed data
        df = pd.read_csv(input_path)
        logger.info(f"Loaded preprocessed data with shape: {df.shape}")

        #One-hot encoding
        ohe = OneHotEncoder(handle_unknown='ignore',drop='first')
        Ore = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,categories=[['low', 'medium', 'high']])

        # Define column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ("ohe",ohe,["gender","platform_usage"]),
                ("ore",Ore,["social_interaction_level"]),
                ("scaler", StandardScaler(), df.select_dtypes(include=['int64', 'float64']).columns.tolist() )
            ],
            remainder='passthrough'
        )

        pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
        
        # Fit and transform the data
        df_transformed = pipeline.fit_transform(df) 
        logger.info("Feature engineering completed.")
        # Save feature engineered data
        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))
        pd.DataFrame(df_transformed).to_csv(output_path, index=False)
        logger.info(f"Feature engineered data saved to: {output_path}")
    except Exception as e:
        logger.error(f"Error during feature engineering: {e}")
        raise