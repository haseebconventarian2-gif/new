from flask import Flask, render_template, request
import os
import pandas as pd
import pickle
import joblib

app = Flask(__name__)

# Paths
ARTIFACT_DIR = os.path.join(os.getcwd(), "artifacts")
FEATURE_STORE = os.path.join(ARTIFACT_DIR, "feature_store.csv")
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessing.pkl")
# prefer tuned model if present
TUNED_MODEL = os.path.join(ARTIFACT_DIR, "best_model_tuned.pkl")
DEFAULT_MODEL = os.path.join(ARTIFACT_DIR, "best_model.pkl")


def load_preprocessor(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_model(path):
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


# Load resources at startup
if not os.path.exists(FEATURE_STORE):
    raise FileNotFoundError(f"Feature store not found at {FEATURE_STORE}")
feature_store = pd.read_csv(FEATURE_STORE)

if not os.path.exists(PREPROCESSOR_PATH):
    raise FileNotFoundError(f"Preprocessor not found at {PREPROCESSOR_PATH}")
preprocessor = load_preprocessor(PREPROCESSOR_PATH)

model_path = TUNED_MODEL if os.path.exists(TUNED_MODEL) else DEFAULT_MODEL
if not os.path.exists(model_path):
    raise FileNotFoundError("No trained model found. Expected one of: best_model_tuned.pkl or best_model.pkl in artifacts/")
model = load_model(model_path)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    message = None

    if request.method == "POST":
        customer_id = request.form.get("customer_id", "").strip()
        if not customer_id:
            message = "Please enter a customer ID."
        else:
            row = feature_store[feature_store['customerID'].astype(str) == str(customer_id)]
            if row.empty:
                message = f"Customer ID '{customer_id}' not found in feature store."
            else:
                # Drop target if present
                X = row.copy()
                if 'Churn' in X.columns:
                    X = X.drop(columns=['Churn'])

                # Preprocess
                X_trans = preprocessor.transform(X)
                try:
                    if hasattr(X_trans, 'toarray'):
                        X_trans = X_trans.toarray()
                except Exception:
                    pass

                # Predict
                y_pred = model.predict(X_trans)

                # Handle probability
                prob = None
                if hasattr(model, 'predict_proba'):
                    try:
                        # prefer class 'Yes' or numeric 1
                        classes = list(model.classes_)
                        if 'Yes' in classes:
                            pos_idx = classes.index('Yes')
                        elif 1 in classes:
                            pos_idx = classes.index(1)
                        else:
                            pos_idx = -1
                        probs = model.predict_proba(X_trans)
                        prob = float(probs[0, pos_idx])
                    except Exception:
                        prob = None

                # Normalize prediction to Yes/No
                pred_label = y_pred[0]
                if isinstance(pred_label, (int, float)):
                    pred_label = 'Yes' if int(pred_label) == 1 else 'No'

                prediction = pred_label
                probability = prob

    return render_template('index.html', prediction=prediction, probability=probability, message=message)


if __name__ == '__main__':
    # Run on localhost:5000
    app.run(host='0.0.0.0', port=5000, debug=False)
