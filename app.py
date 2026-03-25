import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

MODEL_PATH = "churn_model.pkl"
DATA_PATH = "model_telecom_churn_data.csv"

@st.cache_resource
def load_model(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as handle:
            return pickle.load(handle)

@st.cache_data
def load_contract_types(path):
    try:
        data = pd.read_csv(path)
        if "contract_type" in data.columns:
            values = sorted(data["contract_type"].dropna().astype(str).unique().tolist())
            if values:
                return values
    except Exception:
        pass
    return ["Postpaid", "Prepaid"]

@st.cache_data
def load_plan_names(path):
    try:
        data = pd.read_csv(path)
        if "plan_name" in data.columns:
            values = sorted(data["plan_name"].dropna().astype(str).unique().tolist())
            if values:
                return values
    except Exception:
        pass
    return ["Eco"]

def predict_churn(model, tenure_months, contract_type, plan_name, monthly_charges):
    input_df = pd.DataFrame([{
        "tenure_months": float(tenure_months),
        "contract_type": str(contract_type),
        "plan_name": str(plan_name),
        "monthly_charges": float(monthly_charges),
    }])

    if hasattr(model, "predict_proba"):
        churn_prob = float(model.predict_proba(input_df)[0][1])
    else:
        decision = float(model.decision_function(input_df)[0])
        churn_prob = 1.0 / (1.0 + np.exp(-decision))

    churn_label = int(churn_prob >= 0.5)
    return churn_label, churn_prob

def get_feature_importance(model):
    if not hasattr(model, "named_steps"): return None
    preprocess, classifier = None, None

    for name, step in model.named_steps.items():
        if name.lower() in {"preprocess", "preprocessor"}: preprocess = step
        if name.lower() in {"clf", "classifier", "model"}: classifier = step

    if preprocess is None or classifier is None or not hasattr(classifier, "coef_"):
        return None

    try:
        feature_names = preprocess.get_feature_names_out()
    except Exception:
        return None

    coef = classifier.coef_[0]
    return pd.DataFrame({
        "feature": feature_names,
        "importance": np.abs(coef),
        "direction": np.sign(coef),
    }).sort_values("importance", ascending=False)

# ==========================================
# --- UI CONFIGURATION & LAYOUT ---
# ==========================================
st.set_page_config(page_title="Telecom Churn Dashboard", page_icon="📉", layout="wide", initial_sidebar_state="expanded")

# --- MAIN HEADER ---
st.title("📉 Telecom Customer Churn Dashboard")
st.markdown(
    "Predict the likelihood of a customer leaving based on tenure, contract type, plan name, and monthly charges."
)
st.divider()

# --- LOAD RESOURCES ---
try:
    churn_model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Unable to load model: {exc}")
    st.stop()

contract_types = load_contract_types(DATA_PATH)
plan_names = load_plan_names(DATA_PATH)

# --- SIDEBAR (INPUTS) ---
with st.sidebar:
    st.header("👤 Customer Profile")
    st.caption("Set a customer profile and click predict. You can also load a preset.")

    preset_col1, preset_col2 = st.columns(2)
    with preset_col1:
        if st.button("Low Risk", use_container_width=True):
            st.session_state["tenure_months"] = 36
            st.session_state["monthly_charges"] = 30000.0
            st.session_state["contract_type"] = "Postpaid"
            st.session_state["plan_name"] = "ATS" if "ATS" in plan_names else plan_names[0]
    with preset_col2:
        if st.button("High Risk", use_container_width=True):
            st.session_state["tenure_months"] = 3
            st.session_state["monthly_charges"] = 70000.0
            st.session_state["contract_type"] = "Prepaid"
            st.session_state["plan_name"] = "Eco" if "Eco" in plan_names else plan_names[0]
    
    with st.form("prediction_form"):
        # Using a slider for tenure
        tenure_months = st.slider(
            "Tenure (months)",
            min_value=0,
            max_value=120,
            value=int(st.session_state.get("tenure_months", 12)),
            step=1,
            help="How long the customer has been with the company.",
        )
        monthly_charges = st.number_input(
            "Monthly Charges (MMK)",
            min_value=0.0,
            value=float(st.session_state.get("monthly_charges", 30000.0)),
            step=100.0,
            help="Total monthly charge for the customer.",
        )
        contract_type = st.selectbox(
            "Contract Type",
            options=contract_types,
            index=contract_types.index(st.session_state.get("contract_type", contract_types[0]))
            if contract_types
            else 0,
            help="The current active contract.",
        )
        default_plan = st.session_state.get("plan_name", plan_names[0] if plan_names else "Eco")
        if default_plan not in plan_names and plan_names:
            default_plan = plan_names[0]
        plan_name = st.selectbox(
            "Plan Name",
            options=plan_names,
            index=plan_names.index(default_plan) if plan_names and default_plan in plan_names else 0,
            help="The customer's active plan (must match training categories when possible).",
        )
        
        submit_button = st.form_submit_button(label="Predict Churn Risk", use_container_width=True)

# --- MAIN DASHBOARD AREA ---
if submit_button:
    label, prob = predict_churn(churn_model, tenure_months, contract_type, plan_name, monthly_charges)

    st.subheader("Quick Summary")
    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
    summary_col1.metric("Tenure (months)", f"{tenure_months:.0f}")
    summary_col2.metric("Monthly Charges", f"{monthly_charges:,.0f} MMK")
    summary_col3.metric("Contract Type", contract_type)
    summary_col4.metric("Plan Name", plan_name)
    
    # Prediction Results
    st.subheader("Prediction Results")
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.markdown("<br>", unsafe_allow_html=True) # Spacer
        if label == 1:
            st.error("🚨 **High Churn Risk**")
            st.markdown("This customer is highly likely to cancel their service. Consider offering targeted retention incentives immediately.")
        else:
            st.success("✅ **Safe (Low Risk)**")
            st.markdown("This customer is currently stable. Continue standard engagement and support strategies.")
    
    with col2:
        # Gauge Chart for visual probability
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={'suffix': "%", 'font': {'size': 40}},
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability", 'font': {'size': 20}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkgray"},
                'bar': {'color': "black", 'thickness': 0.2},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': "#00cc96"},   # Green (Safe)
                    {'range': [30, 70], 'color': "#ffa15a"},  # Orange (Warning)
                    {'range': [70, 100], 'color': "#ff4b4b"}  # Red (Danger)
                ],
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.divider()
    
    # --- Bottom Row: Feature Import
    st.subheader("What's Driving This Model?")
    importance_df = get_feature_importance(churn_model)

    if importance_df is None:
        st.info("Feature importance is not available for the current model architecture.")
    else:
        top_features = importance_df.head(10).copy()
        top_features["Effect"] = top_features["direction"].map({
            1.0: "Increases Risk", 
            -1.0: "Decreases Risk", 
            0.0: "Neutral"
        })

        fig_bar = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            color="Effect",
            color_discrete_map={
                "Increases Risk": "#ff4b4b",  
                "Decreases Risk": "#00cc96",  
                "Neutral": "gray"
            },
            labels={"importance": "Impact Magnitude", "feature": ""},
        )
        fig_bar.update_layout(
            yaxis={'categoryorder':'total ascending'}, 
            height=400,
            margin=dict(l=10, r=10, t=30, b=10),
            showlegend=True
        )
        st.plotly_chart(fig_bar, use_container_width=True)

else:
    st.info("👈 Enter the customer's details in the sidebar and click **'Predict Churn Risk'** to generate an analysis.")