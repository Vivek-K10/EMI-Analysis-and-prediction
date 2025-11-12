
import os, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.inspection import permutation_importance

# ------------------- Page config -------------------
st.set_page_config(
    page_title="EMIPredict AI — Pro",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------- Paths & config -------------------
DATA_PATH_DEFAULT = os.getenv("EMI_DATA", "data/emi_dataset.csv")
MODEL_DIR = "models"
CLF_PICKLE = os.path.join(MODEL_DIR, "best_classifier.pkl")
REG_PICKLE = os.path.join(MODEL_DIR, "best_regressor.pkl")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "file:" + os.path.abspath("mlruns"))

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("EMIPredictAI_Experiments")

# ------------------- Helper functions -------------------
REQ_NUM = [
    'monthly_salary','groceries_utilities','travel_expenses','other_monthly_expenses',
    'school_fees','college_fees','current_emi_amount','bank_balance','emergency_fund',
    'requested_amount','requested_tenure','age','years_of_employment','monthly_rent',
    'family_size','dependents','credit_score'
]
REQ_CAT = [
    'gender','marital_status','education','employment_type','company_type',
    'house_type','emi_scenario','existing_loans'
]

def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    for c in REQ_NUM:
        if c not in df.columns: df[c] = 0
    for c in REQ_CAT:
        if c not in df.columns: df[c] = "Unknown"
    return df

def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = ensure_columns(df)

    # ---- Coerce numeric-like columns (strip ₹, commas, % etc.) ----
    num_like = [
        'monthly_salary','groceries_utilities','travel_expenses','other_monthly_expenses',
        'school_fees','college_fees','current_emi_amount','bank_balance','emergency_fund',
        'requested_amount','requested_tenure','age','years_of_employment','monthly_rent',
        'family_size','dependents','credit_score'
    ]
    for c in num_like:
        if c in df.columns:
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(r'[^0-9.\-]', '', regex=True),
                errors='coerce'
            )

    # safety: NaNs to 0 for add/sum below
    for c in ['bank_balance','emergency_fund','groceries_utilities','travel_expenses',
              'other_monthly_expenses','school_fees','college_fees','monthly_salary',
              'current_emi_amount']:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    # ---- Ratios with safe divide ----
    def safe_div(a, b):
        a = pd.to_numeric(a, errors="coerce")
        b = pd.to_numeric(b, errors="coerce").replace(0, np.nan)
        out = a / b
        return out.replace([np.inf, -np.inf], np.nan)

    # ---- Engineered features ----
    parts = [p for p in ['groceries_utilities','travel_expenses','other_monthly_expenses','school_fees','college_fees'] if p in df.columns]
    if not parts:
        parts = []
    df['total_expenses'] = df[parts].sum(axis=1, min_count=1) if parts else 0

    df['dti'] = safe_div(df.get('current_emi_amount', 0), df.get('monthly_salary', 0))
    df['eti'] = safe_div(df.get('total_expenses', 0), df.get('monthly_salary', 0))

    # this line used to fail if bank_balance/emergency_fund were strings
    bank_plus_emergency = df.get('bank_balance', 0) + df.get('emergency_fund', 0)
    df['liquidity_ratio'] = safe_div(bank_plus_emergency, df.get('monthly_salary', 0))

    return df


def build_preprocess(df: pd.DataFrame, targets=("emi_eligibility","max_monthly_emi")):
    feats = [c for c in df.columns if c not in targets]
    num_features = [c for c in feats if str(df[c].dtype) != "object"]
    cat_features = [c for c in feats if str(df[c].dtype) == "object"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_features)
    ])
    return pre, feats

def load_data(uploaded, path_default):
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif path_default and os.path.exists(path_default):
        df = pd.read_csv(path_default)
    else:
        st.error("Please upload a dataset or set EMI_DATA env var to a CSV path.")
        st.stop()
    return df

def load_or_quick_train(df: pd.DataFrame):
    os.makedirs(MODEL_DIR, exist_ok=True)
    clf_pipe = joblib.load(CLF_PICKLE) if os.path.exists(CLF_PICKLE) else None
    reg_pipe = joblib.load(REG_PICKLE) if os.path.exists(REG_PICKLE) else None
    if clf_pipe is not None and reg_pipe is not None:
        return clf_pipe, reg_pipe, False

    st.info("Pretrained pickles not found — training quick fallback models on a subset (first run only).")
    df_small = df.sample(min(len(df), 50000), random_state=42).copy()
    pre, feats = build_preprocess(df_small)

    # Quick classifier
    if "emi_eligibility" in df_small.columns:
        Xc = df_small[feats]; yc = df_small["emi_eligibility"]
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, stratify=yc, random_state=42)
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        clf_pipe = Pipeline([("prep", pre), ("model", clf)])
        clf_pipe.fit(Xc_train, yc_train)
        joblib.dump(clf_pipe, CLF_PICKLE)

    # Quick regressor
    if "max_monthly_emi" in df_small.columns:
        Xr = df_small[feats]; yr = df_small["max_monthly_emi"]
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)
        reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        reg_pipe = Pipeline([("prep", pre), ("model", reg)])
        reg_pipe.fit(Xr_train, yr_train)
        joblib.dump(reg_pipe, REG_PICKLE)

    return clf_pipe, reg_pipe, True

def regression_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(1e-9, np.abs(y_true)))))
    return rmse, mae, r2, mape

# ------------------- Sidebar -------------------
with st.sidebar:
    st.header("EMIPredict AI — Pro")
    page = st.radio("Navigate", [
        "🏠 Overview", "🧭 Data Explorer", "📈 Visual Analytics",
        "✅ Predict: Eligibility", "💰 Predict: Max EMI",
        "⭐ Feature Importance", "📒 MLflow & Models", "ℹ️ About"
    ])
    uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
    use_default = st.checkbox("Use default data path", True)
    data_path = DATA_PATH_DEFAULT if use_default else None

# ------------------- Load & Prep -------------------
df = load_data(uploaded, data_path)
df = feature_engineer(df)

clf_pipe, reg_pipe, just_trained = load_or_quick_train(df)

# Build preprocess & splits (for charts/metrics)
targets = ("emi_eligibility","max_monthly_emi")
preprocess, feats = build_preprocess(df)
X = df[feats]
y_clf = df[targets[0]] if targets[0] in df.columns else None
y_reg = df[targets[1]] if targets[1] in df.columns else None

# ------------------- Pages -------------------
if page == "🏠 Overview":
    st.title("EMIPredict AI — Professional Dashboard")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    if y_clf is not None:
        col3.metric("Classes (eligibility)", int(pd.Series(y_clf).nunique()))
    else:
        col3.metric("Classes (eligibility)", 0)

    st.subheader("Data Snapshot")
    st.dataframe(df.head(20))

    st.info("Tip: If this is the first run and models were not found, the app trained quick fallback models automatically.")

elif page == "🧭 Data Explorer":
    st.title("Data Explorer")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in numeric_cols]
    st.write("**Numeric columns:**", len(numeric_cols))
    st.write("**Categorical columns:**", len(cat_cols))

    with st.expander("Summary (numeric)"):
        st.dataframe(df[numeric_cols].describe().T)

    sel = st.selectbox("Choose a numerical column to visualize", numeric_cols)
    if sel:
        fig, ax = plt.subplots()
        ax.hist(df[sel].dropna(), bins=40)
        ax.set_title(f"Distribution: {sel}")
        st.pyplot(fig)

elif page == "📈 Visual Analytics":
    st.title("Visual Analytics")
    # Correlation heatmap (numeric)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) > 1:
        st.subheader("Correlation Heatmap (numeric)")
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(7,6))
        sns.heatmap(df[num_cols].corr(), cmap="coolwarm", center=0)
        st.pyplot(fig)

    # Class balance
    if y_clf is not None:
        st.subheader("Class Balance (Eligibility)")
        st.bar_chart(pd.Series(y_clf).value_counts())

elif page == "✅ Predict: Eligibility":
    st.title("Eligibility Prediction")
    if clf_pipe is None:
        st.warning("Classifier not available.")
    else:
        with st.form("elig_form"):
            c1, c2, c3 = st.columns(3)
            monthly_salary = c1.number_input("Monthly Salary", min_value=0, value=50000)
            current_emi_amount = c1.number_input("Current EMI Amount", min_value=0, value=0)
            bank_balance = c1.number_input("Bank Balance", min_value=0, value=20000)
            emergency_fund = c1.number_input("Emergency Fund", min_value=0, value=10000)
            groceries_utilities = c2.number_input("Groceries & Utilities", min_value=0, value=8000)
            travel_expenses = c2.number_input("Travel Expenses", min_value=0, value=2000)
            other_monthly_expenses = c2.number_input("Other Monthly Expenses", min_value=0, value=1000)
            requested_amount = c3.number_input("Requested Amount", min_value=0, value=150000)
            requested_tenure = c3.number_input("Requested Tenure (months)", min_value=1, value=24)
            age = c3.number_input("Age", min_value=18, value=30)
            gender = c1.selectbox("Gender", ["Male","Female","Other"])
            marital_status = c1.selectbox("Marital Status", ["Single","Married"])
            education = c2.selectbox("Education", ["High School","Graduate","Post Graduate","Professional"])
            employment_type = c2.selectbox("Employment Type", ["Private","Government","Self-employed"])
            company_type = c2.selectbox("Company Type", ["Small","Medium","Large"])
            house_type = c3.selectbox("House Type", ["Rented","Own","Family"])
            emi_scenario = c3.selectbox("EMI Scenario", ["E-commerce Shopping","Home Appliances","Vehicle","Personal Loan","Education"])
            existing_loans = c3.selectbox("Existing Loans", ["Yes","No"])
            submit = st.form_submit_button("Predict")

        if submit:
            row = {
                'monthly_salary': monthly_salary,
                'current_emi_amount': current_emi_amount,
                'bank_balance': bank_balance,
                'emergency_fund': emergency_fund,
                'groceries_utilities': groceries_utilities,
                'travel_expenses': travel_expenses,
                'other_monthly_expenses': other_monthly_expenses,
                'requested_amount': requested_amount,
                'requested_tenure': requested_tenure,
                'age': age,
                'gender': gender,
                'marital_status': marital_status,
                'education': education,
                'employment_type': employment_type,
                'company_type': company_type,
                'house_type': house_type,
                'emi_scenario': emi_scenario,
                'existing_loans': existing_loans
            }
            df_in = pd.DataFrame([row])
            df_in = feature_engineer(df_in)
            pred = clf_pipe.predict(df_in)[0]
            st.success(f"**Predicted Eligibility:** {pred}")
            try:
                conf = float(np.max(clf_pipe.predict_proba(df_in)))
                st.caption(f"Confidence: {conf:.2f}")
            except Exception:
                pass

elif page == "💰 Predict: Max EMI":
    st.title("Maximum Safe EMI Prediction")
    if reg_pipe is None:
        st.warning("Regressor not available.")
    else:
        with st.form("reg_form"):
            c1, c2, c3 = st.columns(3)
            monthly_salary = c1.number_input("Monthly Salary", min_value=0, value=50000)
            current_emi_amount = c1.number_input("Current EMI Amount", min_value=0, value=0)
            bank_balance = c1.number_input("Bank Balance", min_value=0, value=20000)
            emergency_fund = c1.number_input("Emergency Fund", min_value=0, value=10000)
            groceries_utilities = c2.number_input("Groceries & Utilities", min_value=0, value=8000)
            travel_expenses = c2.number_input("Travel Expenses", min_value=0, value=2000)
            other_monthly_expenses = c2.number_input("Other Monthly Expenses", min_value=0, value=1000)
            requested_amount = c3.number_input("Requested Amount", min_value=0, value=150000)
            requested_tenure = c3.number_input("Requested Tenure (months)", min_value=1, value=24)
            age = c3.number_input("Age", min_value=18, value=30)
            submit = st.form_submit_button("Predict")

        if submit:
            row = {
                'monthly_salary': monthly_salary,
                'current_emi_amount': current_emi_amount,
                'bank_balance': bank_balance,
                'emergency_fund': emergency_fund,
                'groceries_utilities': groceries_utilities,
                'travel_expenses': travel_expenses,
                'other_monthly_expenses': other_monthly_expenses,
                'requested_amount': requested_amount,
                'requested_tenure': requested_tenure,
                'age': age
            }
            df_in = pd.DataFrame([row])
            df_in = feature_engineer(df_in)
            pred = float(reg_pipe.predict(df_in)[0])
            st.success(f"**Predicted Max Monthly EMI:** ₹ {pred:,.0f}")

elif page == "⭐ Feature Importance":
    st.title("Feature Importance (Permutation on raw columns)")
    # Use raw columns for names; run permutation_importance on pipeline = safe
    if y_clf is not None and clf_pipe is not None:
        st.subheader("Classifier — Top Features")
        Xc = df[feats]; yc = y_clf
        # sample for speed
        if len(Xc) > 3000:
            Xc = Xc.sample(3000, random_state=42); yc = yc.loc[Xc.index]
        r = permutation_importance(clf_pipe, Xc, yc, n_repeats=5, random_state=42, n_jobs=-1)
        imp = pd.DataFrame({"feature": Xc.columns, "importance": r.importances_mean}).sort_values("importance", ascending=False).head(15)
        st.dataframe(imp)
        fig, ax = plt.subplots(figsize=(7,5)); ax.barh(imp["feature"][::-1], imp["importance"][::-1]); ax.set_title("Classifier — Permutation Importance"); st.pyplot(fig)

    if y_reg is not None and reg_pipe is not None:
        st.subheader("Regressor — Top Features")
        Xr = df[feats]; yr = y_reg
        if len(Xr) > 3000:
            Xr = Xr.sample(3000, random_state=42); yr = yr.loc[Xr.index]
        r2 = permutation_importance(reg_pipe, Xr, yr, n_repeats=5, random_state=42, n_jobs=-1)
        imp2 = pd.DataFrame({"feature": Xr.columns, "importance": r2.importances_mean}).sort_values("importance", ascending=False).head(15)
        st.dataframe(imp2)
        fig2, ax2 = plt.subplots(figsize=(7,5)); ax2.barh(imp2["feature"][::-1], imp2["importance"][::-1]); ax2.set_title("Regressor — Permutation Importance"); st.pyplot(fig2)

elif page == "📒 MLflow & Models":
    st.title("MLflow & Models")
    st.write({"tracking_uri": mlflow.get_tracking_uri(), "experiment": "EMIPredictAI_Experiments"})
    st.write({"classifier_pickle_exists": os.path.exists(CLF_PICKLE), "regressor_pickle_exists": os.path.exists(REG_PICKLE)})
    st.info("Tip: Run `mlflow ui --port 5000` locally and open http://localhost:5000 to inspect runs, metrics, and artifacts.")

elif page == "ℹ️ About":
    st.title("About this App")
    st.markdown("""
**EMIPredict AI — Pro**
- Dual-task ML: **Eligibility classification** + **Max EMI regression**
- Clean feature engineering: DTI, ETI, Liquidity
- Extra models beyond the basic set
- MLflow tracking + saved pipelines
- Deploy-ready for Streamlit Cloud
    """)
