from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import pandas as pd
import os
import pickle
import traceback

app = FastAPI()

# --------------------------- CONFIG --------------------------- #
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
PREPROCESSOR_PATH = os.path.join(ARTIFACTS_DIR, "preprocessing.pkl")
MODEL_CANDIDATES = [
    os.path.join(ARTIFACTS_DIR, "best_model_tuned.pkl"),
    os.path.join(ARTIFACTS_DIR, "best_model.pkl")
]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner",
    "InternetService", "OnlineSecurity", "DeviceProtection",
    "TechSupport", "Contract"
]

# --------------------------- HOME / FORM --------------------------- #
@app.get("/", response_class=HTMLResponse)
async def home():
    html = """
    <html>
      <head>
        <title>Churn Prediction Dashboard</title>
        <style>
          body { font-family: 'Segoe UI', sans-serif; margin: 0; padding: 0; background-color: #f4f6f8; }
          .container { max-width: 700px; margin: 50px auto; background: #fff; padding: 30px; border-radius: 12px; box-shadow: 0 6px 20px rgba(0,0,0,0.1); }
          h1 { text-align: center; color: #333; margin-bottom: 30px; }
          form { display: flex; flex-direction: column; gap: 15px; }
          label { font-weight: 600; margin-bottom: 5px; color: #555; }
          input, select { width: 100%; padding: 10px 12px; border-radius: 6px; border: 1px solid #ccc; font-size: 16px; transition: 0.3s; }
          input:focus, select:focus { border-color: #4CAF50; outline: none; }
          button { background-color: #4CAF50; color: white; padding: 12px; border: none; border-radius: 8px; font-size: 16px; cursor: pointer; transition: 0.3s; }
          button:hover { background-color: #45a049; }

          .row { display: flex; gap: 20px; flex-wrap: wrap; }
          .col { flex: 1 1 45%; }
          @media(max-width: 600px) { .col { flex: 1 1 100%; } }

          /* Modal styles */
          .modal { display: none; position: fixed; z-index: 10; padding-top: 100px; left: 0; top: 0; width: 100%; height: 100%; overflow: auto; background-color: rgba(0,0,0,0.5); }
          .modal-content { background-color: #fff; margin: auto; padding: 20px; border-radius: 12px; width: 80%; max-width: 500px; box-shadow: 0 5px 15px rgba(0,0,0,0.3); }
          .close { color: #aaa; float: right; font-size: 28px; font-weight: bold; cursor: pointer; }
          .close:hover { color: black; }
          .result-label { font-weight: 700; color: #4CAF50; }
          .prob { color: #e67e22; font-weight: 600; }
        </style>
      </head>
      <body>
        <div class="container">
          <h1>Churn Prediction Dashboard</h1>
          <form id="churnForm">
    """

    # Numeric features layout
    html += '<div class="row">'
    for feature in NUMERIC_FEATURES:
        html += f'<div class="col"><label for="{feature}">{feature}</label>'
        if feature == "SeniorCitizen":
            # Dropdown 0/1
            html += f'<select id="{feature}" name="{feature}" required>'
            html += '<option value="0">0</option>'
            html += '<option value="1">1</option>'
            html += '</select>'
        else:
            # Manual decimal numeric input
            html += f'<input type="number" id="{feature}" name="{feature}" placeholder="Enter {feature}" step="any" required>'
        html += '</div>'
    html += '</div>'

    # Categorical features
    for feature in CATEGORICAL_FEATURES:
        html += f'<label for="{feature}">{feature}</label>'
        html += f'<select id="{feature}" name="{feature}" required>'
        if feature == "InternetService":
            html += '<option value="DSL" style="color:blue">DSL</option>'
            html += '<option value="Fiber optic" style="color:purple">Fiber optic</option>'
        elif feature == "gender":
            html += '<option value="Male">Male</option><option value="Female">Female</option>'
        else:
            html += '<option value="Yes" style="color:green">Yes</option>'
            html += '<option value="No" style="color:red">No</option>'
        html += '</select>'

    html += """
            <button type="submit">Predict Churn</button>
          </form>
        </div>

        <!-- Modal -->
        <div id="resultModal" class="modal">
          <div class="modal-content">
            <span class="close">&times;</span>
            <h2>Prediction Result</h2>
            <p id="modelName"></p>
            <p id="predLabel" class="result-label"></p>
            <div id="inputData"></div>
          </div>
        </div>

        <script>
          const form = document.getElementById('churnForm');
          const modal = document.getElementById('resultModal');
          const closeBtn = document.getElementsByClassName('close')[0];

          form.addEventListener('submit', async function(e) {
            e.preventDefault();
            const formData = new FormData(form);
            const response = await fetch('/predict', { method: 'POST', body: formData });
            const text = await response.text();

            // Show modal and insert HTML
            modal.style.display = 'block';
            document.getElementById('modelName').innerHTML = text.match(/<strong>Model:<\/strong> (.*?)<\\/p>/)?.[1] || '';
            document.getElementById('predLabel').innerHTML = text.match(/<strong>Predicted label:<\/strong> (.*?)<\\/p>/)?.[1] || '';
            document.getElementById('inputData').innerHTML = text.match(/<table.*table>/)?.[0] || '';
          });

          closeBtn.onclick = function() { modal.style.display = "none"; }
          window.onclick = function(event) { if(event.target == modal) modal.style.display = "none"; }
        </script>
      </body>
    </html>
    """
    return HTMLResponse(content=html)

# --------------------------- HELPER FUNCTIONS --------------------------- #
def load_preprocessor(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def load_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    return pickle.load(f), p
            except Exception:
                continue
    return None, None

# --------------------------- PREDICTION --------------------------- #
@app.post("/predict")
async def predict(request: Request):
    form = await request.form()
    
    input_dict = {}
    for feature in NUMERIC_FEATURES:
        value = form.get(feature)
        try:
            input_dict[feature] = [float(value)]
        except:
            return HTMLResponse(f"<h3>Invalid numeric value for {feature}</h3>")

    for feature in CATEGORICAL_FEATURES:
        input_dict[feature] = [form.get(feature)]

    input_df = pd.DataFrame(input_dict)

    if not os.path.exists(PREPROCESSOR_PATH):
        return HTMLResponse("<h3>Preprocessor not found. Please run data transformation first.</h3>")

    try:
        preprocessor = load_preprocessor(PREPROCESSOR_PATH)
    except Exception:
        tb = traceback.format_exc()
        return HTMLResponse(f"<h3>Failed to load preprocessor:</h3><pre>{tb}</pre>")

    try:
        X = preprocessor.transform(input_df)
    except Exception:
        tb = traceback.format_exc()
        return HTMLResponse(f"<h3>Preprocessing failed:</h3><pre>{tb}</pre>")

    model, model_path = load_model()
    if model is None:
        return HTMLResponse("<h3>No model found in artifacts.</h3>")

    try:
        proba = None
        try:
            proba = model.predict_proba(X)
        except Exception:
            pass

        pred = model.predict(X)
        pred_label = pred[0]
        prob_str = ""
        if proba is not None and proba.shape[1] == 2:
            prob = proba[0, 1]
            prob_str = f" (probability {prob:.3f})"

        html = f"""
        <html>
        <body>
            <p><strong>Model:</strong> {os.path.basename(model_path)}</p>
            <p><strong>Predicted label:</strong> {pred_label}{prob_str}</p>
            {input_df.to_html(index=False)}
        </body>
        </html>
        """
        return HTMLResponse(html)
    except Exception:
        tb = traceback.format_exc()
        return HTMLResponse(f"<h3>Prediction failed:</h3><pre>{tb}</pre>")

# --------------------------- RUN --------------------------- #
if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    try:
        port = int(os.getenv("PORT", "8000"))
    except ValueError:
        port = 8000
    uvicorn.run(app, host=host, port=port)
