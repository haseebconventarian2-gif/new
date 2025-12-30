import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


from pipeline.training_pipeline import TrainingPipeline

if __name__ == "__main__":
    csv_path = "./WA_Fn-UseC_-Telco-Customer-Churn.csv"
    schema_path = "./config/schema.yaml"

    pipeline = TrainingPipeline()
    report = pipeline.run_pipeline(csv_path, schema_path)

    print("\n===== TRAINING RESULTS =====")
    print("Best model:", report["best_model"])
    print("Accuracy:", report["accuracy"])
    print("Precision:", report["precision"])
    print("Recall:", report["recall"])
    print("F1 Score:", report["f1_score"])
