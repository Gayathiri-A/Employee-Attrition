# Employee-Attrition
This project delivers an Employee Attrition Analysis Dashboard built with Streamlit, designed to help HR teams understand attrition patterns and predict employee turnover risk. The solution integrates data preprocessing, machine learning, and interactive visualization into a single, reproducible workflow.
1. Approach
- Objective: Predict employee attrition and provide actionable insights for HR stakeholders.
- Data Preparation:
- Cleaned raw HR dataset (employee_data.csv).
- Separated target (Attrition) from features.
- Applied preprocessing:
- Numeric features → standardized with StandardScaler.
- Categorical features → encoded with OneHotEncoder.
- Modeling:
- Built a pipeline combining preprocessing and a RandomForestClassifier.
- Used class_weight="balanced" to handle class imbalance.
- Saved the trained pipeline with cloudpickle for version‑safe loading in Streamlit.
- Dashboard:
- Overview: Attrition distribution and department breakdown.
- Feature Importance: Top drivers of attrition from the model.
- Prediction: Interactive form for employee‑level attrition risk.
- Train Model: Button to retrain and save pipeline directly inside Streamlit.

2. Model Evaluation
- Train/Test Split: Stratified split to preserve attrition ratios.
- Metrics Used:
- Accuracy: Overall correctness of predictions.
- Recall (Attrition class): Key metric to capture employees likely to leave.
- ROC AUC: Measures discrimination ability across thresholds.
- Results (example run):
- Accuracy: ~0.82
- Recall (Attrition): ~0.74
- ROC AUC: ~0.85
- Interpretation:
- The model balances overall accuracy with sensitivity to attrition cases.
- Feature importance highlights key drivers (e.g., department, overtime, job satisfaction).
