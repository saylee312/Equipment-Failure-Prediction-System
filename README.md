# 🛠 Equipment Failure Prediction in Manufacturing Plants

An end-to-end Machine Learning system to predict equipment failures in manufacturing environments using sensor data and operational metrics.
The project includes a trained ML model, a FastAPI backend for inference and retraining, and a Streamlit dashboard for interactive use.

# Project Overview
Unexpected machine failures cause production downtime and financial losses in manufacturing plants.
This project aims to predict failures before they happen using historical machine data, enabling predictive maintenance strategies.

The system:

1. Trains a classification model on equipment sensor data
2. Exposes REST APIs using FastAPI
3. Provides a Streamlit web dashboard
4. Supports single predictions and batch CSV uploads
5. Displays evaluation metrics visually

# Machine Learning Pipeline
1. Data Loading & Cleaning
2. Feature Engineering
3. Scaling using StandardScaler
4. Model Training (Scikit-learn)
5. Evaluation & Metrics Saving
6. Model Serialization (.pkl)
7. Deployment via FastAPI
8. Frontend via Streamlit

# Tech Stack

1. Python 3.10+
2. Scikit-learn
3. Pandas & NumPy
4. FastAPI
5. Uvicorn
6. Streamlit
7. Requests

# How to run the project
1. Start FastAPI backend uvicorn app:app --reload
2. Start Streamlit frontend streamlit run frontend_app.py
3. Access in browser: API: http://127.0.0.1:8000 Frontend: http://localhost:8501


# Key Learnings
1. End-to-end ML pipeline design
2. Feature engineering & scaling
3. Model evaluation (Accuracy, Precision, Recall, F1)
4. FastAPI for ML inference
5. Streamlit dashboards
6. Batch CSV predictions
7. API–frontend integration
8. MLOps fundamentals

