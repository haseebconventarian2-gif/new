from components.data_ingestion import DataIngestion
from components.data_validation import DataValidator, load_csv_data, load_schema
from components.data_transformation import DataTransformation
from components.model_trainer import read_transformed_data, train_and_evaluate_models
from entity.config_entity import DataIngestionConfig


class TrainingPipeline:
    def run_pipeline(self, csv_path: str, schema_path: str):
        # 1️⃣ Data Ingestion
        data_ingestion = DataIngestion(csv_path, DataIngestionConfig())
        ingestion_artifact = data_ingestion.export_and_split()

         #2️⃣ Data Validation
        test_data = load_csv_data(ingestion_artifact.test_file_path)
        schema = load_schema(schema_path)

        validator = DataValidator(test_data, schema)
        validator.validate()
        validator.summary()

        # 3️⃣ Data Transformation
        transformation = DataTransformation(ingestion_artifact, schema_path)
        transformation_artifact = transformation.initiate_data_transformation()

        # 4️⃣ Model Training
        train_df, test_df = read_transformed_data(
            transformation_artifact.transformed_train_path,
            transformation_artifact.transformed_test_path
        )

        best_model, report = train_and_evaluate_models(train_df, test_df)

        return report
