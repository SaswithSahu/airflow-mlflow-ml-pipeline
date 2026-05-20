from app.core.logger import get_logger
from app.config import settings
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder,OrdinalEncoder
from sklearn.model_selection import train_test_split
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
        logger.info(f"{df.head()}")

        X_train,X_test,y_train,y_test = train_test_split(df.drop("depression_label",axis=1),df["depression_label"],test_size=0.2,random_state=42,stratify=df["depression_label"])

        #One-hot encoding
        ohe = OneHotEncoder(handle_unknown='ignore',drop='first')
        Ore = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1,categories=[['low', 'medium', 'high']])

        # Define column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ("ohe",ohe,["gender","platform_usage"]),
                ("ore",Ore,["social_interaction_level"]),
                # ("scaler", StandardScaler(), df.select_dtypes(include=['int64', 'float64']).columns.tolist() )
            ],
            remainder='passthrough'
        )

        pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
        
        # Fit and transform the data
        X_train = pipeline.fit_transform(X_train)
        X_test = pipeline.transform(X_test) 
        logger.info("Feature engineering completed.")
        # Save feature engineered data
        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))
        output_dir = os.path.dirname(output_path)

        train_features_path = os.path.join(output_dir, "train_features.csv")
        test_features_path = os.path.join(output_dir, "test_features.csv")
        train_labels_path = os.path.join(output_dir, "train_labels.csv")
        test_labels_path = os.path.join(output_dir, "test_labels.csv")

        pd.DataFrame(X_train).to_csv(train_features_path, index=False)
        pd.DataFrame(X_test).to_csv(test_features_path, index=False)
        pd.DataFrame(y_train).to_csv(train_labels_path, index=False)
        pd.DataFrame(y_test).to_csv(test_labels_path, index=False)
        logger.info(f"Feature engineered data saved to: {output_path}")
    except Exception as e:
        logger.error(f"Error during feature engineering: {e}")
        raise

if __name__ == "__main__":
    # Example usage
    preprocessed_data_path = os.path.join(settings.BASE_DIR, "data", "preprocessed", "dataset_preprocessed.csv")
    feature_engineered_data_path = os.path.join(settings.BASE_DIR, "data", "feature_engineered", "feature_engineered_train.csv")
    feature_engineering(preprocessed_data_path, feature_engineered_data_path)