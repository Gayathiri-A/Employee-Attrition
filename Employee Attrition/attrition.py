import streamlit as st
import pandas as pd
import os
import cloudpickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Utility: Load pipeline safely
# -----------------------------
def load_pipeline(path="models/attrition_pipeline.pkl"):
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                pipeline = cloudpickle.load(f)
            return pipeline
        except Exception as e:
            st.error(f"❌ Failed to load pipeline: {e}")
            return None
    else:
        return None

# -----------------------------
# Utility: Train and save pipeline
# -----------------------------
def train_and_save_pipeline(data_path="C:\\Users\\Gayathiri A\\Downloads\\Employee-Attrition - Employee-Attrition.csv", save_path="models/attrition_pipeline.pkl"):
    if not os.path.exists("C:\\Users\\Gayathiri A\\Downloads\\Employee-Attrition - Employee-Attrition.csv"):
        st.error("❌ Raw dataset not found. Please place employee_data.csv in the project folder.")
        return None

    df = pd.read_csv(data_path)
    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    numeric_cols = X.select_dtypes(include=["int64", "float64", "bool"]).columns

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=10,
                                         class_weight="balanced", random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    pipeline.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    with open(save_path, "wb") as f:
        cloudpickle.dump(pipeline, f)

    # Save processed dataset for charts
    df.to_csv("data/processed_data.csv", index=False)

    st.success("✅ Model trained and saved successfully!")
    return pipeline

# -----------------------------
# Load pipeline and data
# -----------------------------
pipeline = load_pipeline()
DATA_PATH = "data/processed_data.csv"
df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else None

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Feature Importance", "Prediction", "Train Model"])

# -----------------------------
# Page: Overview
# -----------------------------
if page == "Overview":
    st.title("Attrition Overview")

    if df is not None:
        with st.expander("Attrition Distribution"):
            fig, ax = plt.subplots()
            sns.countplot(x="Attrition", data=df, ax=ax)
            st.pyplot(fig)

        with st.expander("Attrition by Department"):
            fig, ax = plt.subplots()
            sns.countplot(x="Department", hue="Attrition", data=df, ax=ax)
            st.pyplot(fig)
    else:
        st.info("Upload or generate processed_data.csv to see charts.")

# -----------------------------
# Page: Feature Importance
# -----------------------------
elif page == "Feature Importance":
    st.title("Feature Importance")

    if pipeline is not None and hasattr(pipeline.named_steps["model"], "feature_importances_"):
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        cat_features = preprocessor.transformers_[1][1].get_feature_names_out(
            preprocessor.transformers_[1][2]
        )
        num_features = preprocessor.transformers_[0][2]
        feature_names = list(num_features) + list(cat_features)

        importances = model.feature_importances_
        feat_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        feat_imp = feat_imp.sort_values("Importance", ascending=False).head(15)

        st.bar_chart(feat_imp.set_index("Feature"))
    else:
        st.info("Train and save a pipeline with feature importances to view this page.")

# -----------------------------
# Page: Prediction
# -----------------------------
elif page == "Prediction":
    st.title("Attrition Prediction")

    if pipeline is not None and df is not None:
        st.write("Enter employee details:")

        input_data = {}
        for col in df.drop("Attrition", axis=1).columns:
            if df[col].dtype == "object":
                options = df[col].unique().tolist()
                input_data[col] = st.selectbox(col, options)
            else:
                input_data[col] = st.number_input(col, value=float(df[col].median()))

        if st.button("Predict"):
            input_df = pd.DataFrame([input_data])
            prediction = pipeline.predict(input_df)[0]
            prob = pipeline.predict_proba(input_df)[0][1]

            st.success(f"Prediction: {'Attrition' if prediction == 1 else 'No Attrition'}")
            st.info(f"Probability of Attrition: {prob:.2f}")
    else:
        st.warning("⚠️ Pipeline or dataset missing. Cannot run predictions.")

# -----------------------------
# Page: Train Model
# -----------------------------
elif page == "Train Model":
    st.title("Train Model")
    if st.button("Train and Save Pipeline"):
        pipeline = train_and_save_pipeline()