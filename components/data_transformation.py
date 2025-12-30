import os
import sys
import pickle
import pandas as pd
import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact
)


class DataTransformationConfig:
    transformed_train_dir = os.path.join("artifacts", "transformed_train")
    transformed_test_dir = os.path.join("artifacts", "transformed_test")
    preprocessing_object_path = os.path.join("artifacts", "preprocessing.pkl")


class DataTransformation:
    def __init__(self, ingestion_artifact: DataIngestionArtifact, schema_path: str):
        self.ingestion_artifact = ingestion_artifact
        self.schema_path = schema_path
        self.config = DataTransformationConfig()

    def read_schema(self):
        import yaml
        with open(self.schema_path, "r") as file:
            return yaml.safe_load(file)

    def get_preprocessor(self, schema):
        # Only use the selected 7 features
        num_features = schema.get("num_features", [])
        cat_features = schema.get("categorical_features", [])

        num_pipeline = Pipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=5)),
                ("scaler", StandardScaler())
            ]
        )

        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

        cat_pipeline = Pipeline(
            steps=[
                ("onehot", ohe)
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", num_pipeline, num_features),
                ("cat", cat_pipeline, cat_features)
            ]
        )

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        schema = self.read_schema()

        train_df = pd.read_csv(self.ingestion_artifact.train_file_path)
        test_df = pd.read_csv(self.ingestion_artifact.test_file_path)

        num_features = schema.get("num_features", [])
        cat_features = schema.get("categorical_features", [])

        expected_features = set(num_features + cat_features)

        if expected_features - set(train_df.columns):
            raise ValueError("Schema features missing in training data")

        if expected_features - set(test_df.columns):
            raise ValueError("Schema features missing in test data")

        # Convert numeric columns
        for col in num_features:
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

        preprocessor = self.get_preprocessor(schema)

        X_train = train_df[list(expected_features)]
        y_train = train_df["Churn"]

        X_test = test_df[list(expected_features)]
        y_test = test_df["Churn"]

        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        if hasattr(X_train_transformed, "toarray"):
            X_train_transformed = X_train_transformed.toarray()
        if hasattr(X_test_transformed, "toarray"):
            X_test_transformed = X_test_transformed.toarray()

        try:
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [f"feature_{i}" for i in range(X_train_transformed.shape[1])]

        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_transformed, y_train
        )

        os.makedirs(self.config.transformed_train_dir, exist_ok=True)
        os.makedirs(self.config.transformed_test_dir, exist_ok=True)

        train_path = os.path.join(self.config.transformed_train_dir, "train_transformed.csv")
        test_path = os.path.join(self.config.transformed_test_dir, "test_transformed.csv")

        train_df_final = pd.DataFrame(X_train_resampled, columns=feature_names)
        train_df_final["Churn"] = y_train_resampled

        test_df_final = pd.DataFrame(X_test_transformed, columns=feature_names)
        test_df_final["Churn"] = y_test.values

        train_df_final.to_csv(train_path, index=False)
        test_df_final.to_csv(test_path, index=False)

        with open(self.config.preprocessing_object_path, "wb") as file:
            pickle.dump(preprocessor, file)

        return DataTransformationArtifact(
            transformed_train_path=train_path,
            transformed_test_path=test_path,
            preprocessing_object_path=self.config.preprocessing_object_path
        )
