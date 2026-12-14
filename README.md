# 🚀 ML Studio – Dataset Analyzer

**An Interactive Machine Learning Platform for Dataset Analysis, Model Training, Evaluation, and Prediction.**

ML Studio is a full-stack web application that enables users to analyze their own CSV datasets, train machine learning models, optimize hyperparameters, visualize model performance, and generate predictions — all through an intuitive interface without writing a single line of machine learning code.

Built with **React, Vite, FastAPI, and Scikit-learn**, ML Studio brings the complete machine learning workflow into one platform.

---

## ✨ Key Features

### 📊 1. Dataset Analysis & Profiling
- Upload CSV datasets directly through the web interface.
- Automatically detect CSV delimiters.
- View dataset dimensions (rows and columns).
- Identify missing values and duplicate records.
- Preview the first 8 rows of the dataset.
- Explore column data types and statistical summaries.
- Analyze numerical correlations and data distributions.

### 🤖 2. Machine Learning Model Training
Supports both classification and regression tasks with 11 machine learning algorithms.

**Classification Algorithms**
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM)

**Regression Algorithms**
- Linear Regression
- Polynomial Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regression (SVR)

### ⚙️ 3. Automated Data Preprocessing
- Missing numerical values handled using median imputation.
- Missing categorical values handled using most-frequent imputation.
- Numerical feature scaling using StandardScaler.
- Categorical feature transformation using One-Hot Encoding.
- Automated preprocessing through Scikit-learn pipelines.

### 🎯 4. Hyperparameter Optimization
- GridSearchCV for automated hyperparameter tuning.
- Up to 3-fold cross-validation.
- Weighted F1-score optimization for classification.
- RMSE-based optimization for regression.
- Automatic selection of the best-performing model configuration.

### 📈 5. Model Evaluation & Visualization

**Classification Evaluation**
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score (binary classification)
- Confusion Matrix
- ROC Curve

**Regression Evaluation**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Actual vs. Predicted Visualization
- Residual Analysis

### 🔮 6. Machine Learning Predictions
- Generate predictions using trained models.
- Automatically generate input forms based on selected features.
- Display predicted classes for classification.
- Display class probabilities and prediction confidence.
- Predict numerical values for regression tasks.

---

## 🏗️ System Architecture

ML Studio follows a modular full-stack architecture consisting of a React frontend, FastAPI backend, machine learning engine, and local storage system.

### Architecture Diagram

```mermaid
flowchart TB
    U(["User"])

    subgraph FRONTEND["Frontend Layer – React + Vite"]
        UI["User Interface"]
        UP["Dataset Upload"]
        DP["Dataset Profile"]
        TC["Training Configuration"]
        EV["Evaluation Dashboard"]
        PR["Prediction Interface"]

        UI --> UP
        UI --> DP
        UI --> TC
        UI --> EV
        UI --> PR
    end

    subgraph BACKEND["Backend Layer – FastAPI"]
        API["REST API"]
        DS["Dataset Service"]
        TR["Training Service"]
        PS["Prediction Service"]
    end

    subgraph ML["Machine Learning Layer – Scikit-learn"]
        PRE["Preprocessing Pipeline"]
        GS["GridSearchCV"]
        MOD["11 ML Algorithms"]
        MET["Model Evaluation"]
    end

    subgraph STORAGE["Local Storage Layer"]
        CSV[("Uploaded CSV Files")]
        META[("Dataset Metadata")]
        MODEL[("Trained Models – Joblib")]
    end

    U --> UI
    UP --> API
    DP --> API
    TC --> API
    PR --> API

    API --> DS
    API --> TR
    API --> PS

    DS --> CSV
    DS --> META
    TR --> CSV
    TR --> PRE
    PRE --> GS
    GS --> MOD
    MOD --> MET
    MET --> MODEL

    PS --> MODEL
    PS --> API

    API --> EV
    API --> PR
    EV --> UI
```

### Architecture Workflow

1. **User Interaction:** Users interact with the React frontend to upload datasets, configure machine learning tasks, and request predictions.
2. **API Communication:** Axios communicates with the FastAPI backend through REST API endpoints.
3. **Dataset Processing:** The dataset service reads uploaded CSV files, generates statistical profiles, and stores dataset metadata.
4. **Machine Learning Pipeline:** The training engine preprocesses data, performs hyperparameter tuning, and trains the selected algorithm.
5. **Model Evaluation:** The trained model is evaluated using task-specific metrics and visualization data.
6. **Model Storage:** Trained pipelines and associated metadata are serialized and stored using Joblib.
7. **Prediction:** The prediction service loads the selected trained model and generates predictions using user-provided feature values.
8. **Results Visualization:** Evaluation metrics, charts, and predictions are displayed through the React interface.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React.js, Vite |
| Styling | CSS3 |
| Data Visualization | Recharts |
| API Communication | Axios |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Optimization | GridSearchCV |
| Model Serialization | Joblib |
| API Documentation | Swagger UI (OpenAPI) |
| Data Storage | Local File System |

---

## 📂 Project Structure

```text
ML-Studio/
│
├── backend/
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   │
│   │   ├── main.py
│   │   │
│   │   ├── routes/
│   │   │   └── api.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── models.py
│   │   │
│   │   ├── services/
│   │   │   ├── dataset_service.py
│   │   │   └── storage.py
│   │   │
│   │   └── ml/
│   │       └── training.py
│   │
│   ├── uploads/
│   ├── models/
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   │
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── styles.css
│   │   │
│   │   └── services/
│   │       └── api.js
│   │
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── .env.example
│
├── .gitignore
└── README.md
```

---

## ⚡ Getting Started

Follow these steps to run ML Studio locally.

### Prerequisites

Make sure the following are installed:

- Python 3.10 – 3.13
- Node.js 18, 20, or 22+
- npm
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project:

```bash
cd Dataset-Analyzer-main
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment configuration file:

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Backend will run at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

### 3. Frontend Setup

Open a new terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Create the environment configuration file:

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Start the development server:

```bash
npm run dev
```

Frontend will run at:

`http://localhost:5173`

---

## 🔧 Environment Configuration

### Backend – `backend/.env`

| Variable | Default Value | Description |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |

### Frontend – `frontend/.env`

| Variable | Default Value | Description |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000` | FastAPI backend URL |

---

## 📖 How to Use ML Studio

**Step 1 – Upload Dataset**

Upload a CSV file containing your dataset. ML Studio automatically analyzes and generates a dataset profile.

**Step 2 – Explore Dataset**

Review the dataset dimensions, column information, missing values, duplicates, statistical summaries, and data preview.

**Step 3 – Configure Machine Learning**

- Select the target column.
- Choose the feature columns.
- Select Classification or Regression.
- Choose a machine learning algorithm.
- Select the train-test split ratio.

**Step 4 – Train Model**

Click the Train Model button. The backend performs preprocessing, hyperparameter optimization, cross-validation, and model training.

**Step 5 – Evaluate Performance**

Explore the evaluation metrics, confusion matrix, ROC curve, actual-versus-predicted chart, and residual plots, depending on the selected task.

**Step 6 – Generate Predictions**

Enter the required feature values into the generated prediction form and click Predict to receive the model output.

---

## 🔌 API Documentation

ML Studio provides RESTful API endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check backend health |
| POST | `/api/upload` | Upload a CSV dataset |
| GET | `/api/dataset/{dataset_id}` | Retrieve dataset profile |
| POST | `/api/train` | Train and optimize a model |
| GET | `/api/model/{model_id}` | Retrieve model metadata |
| POST | `/api/predict` | Generate predictions |

### Example: Model Training Request

**POST** `/api/train`

```json
{
  "dataset_id": "your_dataset_id",
  "target_column": "price",
  "feature_columns": [
    "area",
    "bedrooms",
    "city"
  ],
  "task": "regression",
  "algorithm": "random_forest_regressor",
  "test_size": 0.2
}
```

### Example: Prediction Request

**POST** `/api/predict`

```json
{
  "model_id": "your_model_id",
  "values": {
    "area": 1200,
    "bedrooms": 3,
    "city": "Kolkata"
  }
}
```

### Available Algorithm IDs

| Algorithm | ID |
|---|---|
| Logistic Regression | `logistic_regression` |
| Decision Tree Classifier | `decision_tree_classifier` |
| Random Forest Classifier | `random_forest_classifier` |
| K-Nearest Neighbors | `knn` |
| Naive Bayes | `naive_bayes` |
| Support Vector Machine | `svm` |
| Linear Regression | `linear_regression` |
| Polynomial Regression | `polynomial_regression` |
| Decision Tree Regressor | `decision_tree_regressor` |
| Random Forest Regressor | `random_forest_regressor` |
| Support Vector Regression | `svr` |

---

## 🧠 Machine Learning Workflow

The application follows a structured machine learning pipeline:

```mermaid
flowchart TD
    A["Upload CSV Dataset"]
    B["Dataset Analysis"]
    C["Select Target & Features"]
    D["Choose ML Task & Algorithm"]
    E["Remove Duplicate Rows"]
    F["Handle Missing Values"]
    G["Feature Scaling & Encoding"]
    H["Train-Test Split"]
    I["GridSearchCV Optimization"]
    J["Train Best Model"]
    K["Evaluate Model"]
    L["Save Trained Model"]
    M["Generate Predictions"]

    A --> B --> C --> D --> E --> F
    F --> G --> H --> I --> J --> K
    K --> L --> M
```

---

## 📊 Model Evaluation

ML Studio uses different evaluation metrics depending on the machine learning task.

### Classification

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures the correctness of positive predictions |
| Recall | Measures the ability to identify positive instances |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures binary classification discrimination |

### Regression

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Average squared prediction error |
| RMSE | Square root of the mean squared error |
| R² Score | Measures explained variance |

For classification, hyperparameter tuning uses weighted F1-score.

For regression, hyperparameter tuning uses negative RMSE, where scores closer to zero indicate better performance.

---

## 💾 Data & Model Storage

ML Studio uses the local file system to store uploaded datasets, dataset metadata, and trained machine learning models.

| Directory | Purpose |
|---|---|
| `backend/uploads/` | Stores uploaded CSV datasets and metadata |
| `backend/models/` | Stores serialized trained ML pipelines |

Trained models are serialized using Joblib, allowing the application to load previously trained models for predictions.

---

## 🎯 Project Objectives

- Simplify machine learning model development.
- Make machine learning accessible through a graphical interface.
- Automate dataset profiling and preprocessing.
- Provide multiple classification and regression algorithms.
- Reduce manual hyperparameter selection through GridSearchCV.
- Make model evaluation understandable through visualizations.
- Enable predictions using previously trained models.

---

## 👩‍💻 Authors

**Satyam Sharma**

**Arshika Singh**

---

## ⭐ Support

If you find ML Studio interesting or useful, consider giving this repository a star ⭐ on GitHub.

**ML Studio – From Raw Data to Intelligent Predictions.**
