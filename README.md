<div align="center">

# Telco Customer Churn Prediction

End-to-end telco customer churn prediction project with EDA, ML pipelines, experiment tracking, and FastAPI deployment.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Reference%20Implementation-6366F1?style=for-the-badge)

[Story](#-the-story) · [Features](#-features) · [Setup](#-getting-started) · [Configuration](#-configuration)

</div>

---

## 🎯 Overview

End-to-end telco customer churn prediction project with EDA, ML pipelines, experiment tracking, and FastAPI deployment.

## 📖 The Story

Customer churn is not only a classification problem; it is a chain of decisions that starts with messy customer data and ends with an action someone can understand. This project was built to model that entire journey instead of stopping at a notebook accuracy score.

The raw Telco dataset moves through schema validation, transformation, training, evaluation, and artifact persistence. Experiments remain available for exploration, while reusable components turn the work into a repeatable pipeline. A FastAPI dashboard then carries the chosen model from the training environment into an interactive prediction experience.

The project now serves as an end-to-end ML engineering example. A natural next step is experiment tracking, cross-validation, explainability, drift monitoring, and a documented model card describing appropriate and inappropriate uses.

## ✨ Features

- Exploratory data analysis
- Reusable preprocessing and training pipeline
- Model evaluation and saved artifacts
- FastAPI prediction interface

## 🧰 Tech Stack

| Technology | Purpose |
| --- | --- |
| **Python** | Primary programming language |
| **pandas** | Data analysis and transformation |
| **scikit-learn** | Machine-learning models and evaluation |
| **imbalanced-learn** | Class-imbalance handling |
| **FastAPI** | API and web server |

## 🚀 Getting Started

```bash
git clone https://github.com/haseebconventarian2-gif/Churn-Prediction.git
cd Churn-Prediction
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## ⚙️ Configuration

No external API credentials are required.

> Store credentials in `.env` and never commit secrets.

## ▶️ Run

```bash
python main.py

# Start the prediction dashboard
uvicorn web_app_fastapi:app --reload
```

## 📌 Project Status

This is a learning and reference implementation. Review security, validation, monitoring, and deployment settings before production use.

## 🧩 Detailed Code Reference

**Runtime flow:** `Dataset -> validation -> transformation -> training -> evaluation -> artifacts -> API`

### 📁 Repository Map

- `__pycache__/` - supporting package or resources
- `artifacts/` - supporting package or resources
- `components/` - supporting package or resources
- `config/` - supporting package or resources
- `configuration/` - supporting package or resources
- `constants/` - supporting package or resources
- `EDA/` - supporting package or resources
- `entity/` - supporting package or resources
- `experiments/` - supporting package or resources
- `main.py` - project file
- `ML project.code-workspace` - project file
- `pipeline/` - supporting package or resources
- `README.md` - project file
- `requirements.txt` - project file
- `scripts/` - supporting package or resources
- `telco_churn_cleaned.csv` - project file
- `Telco_Churn_EDA.ipynb` - project file
- `templates/` - supporting package or resources
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` - project file
- `web_app.py` - project file

## 🧪 Validation Checklist

1. Install dependencies in a clean virtual environment.
2. Configure only the environment variables needed by enabled integrations.
3. Start the documented entry point and test its health or root route.
4. Exercise successful and invalid requests.
5. Confirm secrets, private datasets, indexes, and model artifacts are ignored.

## 🔒 Production Checklist

- Use managed secret storage.
- Add authentication, authorization, rate limiting, and request-size limits.
- Add automated tests, structured logs, monitoring, and health checks.
- Pin and audit dependencies.
- Define retention and privacy controls for audio and customer data.

> This README reflects the current codebase. External AI, telephony, and messaging features require their respective accounts, assets, and approvals.




## 🛠 Troubleshooting

<details>
<summary><strong>The application does not start</strong></summary>

Confirm the virtual environment is active, install `requirements.txt`, and check that every required environment variable is defined.
</details>

<details>
<summary><strong>An AI or messaging service cannot be reached</strong></summary>

Verify the endpoint, credentials, deployment names, network access, and external service status. Restart the application after changing `.env`.
</details>

<details>
<summary><strong>A model, index, or artifact is missing</strong></summary>

Run the repository's documented build or training step and confirm that generated files are stored at the paths expected by the code.
</details>
