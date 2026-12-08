import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from train_model import load_or_train_models, SENSOR_COLUMNS, FAULT_LABELS

st.set_page_config(page_title="Predictive Equipment Maintenance", page_icon="⚙️", layout="wide")

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.block-container {padding-top: 1.6rem;}
.metric-card {background: white; padding: 16px; border-radius: 12px; border: 1px solid #e6eaf0;}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ Predictive Equipment Maintenance")
st.caption("Industrial IoT • Sensor-based failure prediction • Multi-class fault classification")

with st.sidebar:
    st.header("Project overview")
    st.write("This demonstration uses machine sensor readings to estimate whether a machine is likely to fail and classify the possible fault.")
    st.info("The included dataset is synthetic and intended for an academic demonstration, not real industrial deployment.")
    st.write("**Sensors used**")
    st.write("• Temperature (°C)\n• Vibration (mm/s)\n• RPM\n• Torque (Nm)")

@st.cache_resource(show_spinner="Training and evaluating the machine-learning models...")
def get_results():
    return load_or_train_models()

try:
    results = get_results()
except Exception as exc:
    st.error(f"Could not train/load the models: {exc}")
    st.code("pip install -r requirements.txt")
    st.stop()

models = results["models"]
metrics = results["metrics"]
best_name = results["best_model_name"]
best_model = models[best_name]
data = results["data"]

tab1, tab2, tab3, tab4 = st.tabs(["Live prediction", "Model comparison", "Dataset explorer", "About the ML pipeline"])

with tab1:
    st.subheader("Enter machine sensor readings")
    st.write("Adjust the sensor values and select **Predict machine condition**.")
    c1, c2 = st.columns(2)
    with c1:
        temperature = st.number_input("Temperature (°C)", min_value=20.0, max_value=150.0, value=75.0, step=1.0)
        vibration = st.number_input("Vibration (mm/s)", min_value=0.0, max_value=30.0, value=4.0, step=0.1)
    with c2:
        rpm = st.number_input("RPM", min_value=300.0, max_value=5000.0, value=1800.0, step=50.0)
        torque = st.number_input("Torque (Nm)", min_value=5.0, max_value=300.0, value=100.0, step=5.0)

    if st.button("🔍 Predict machine condition", type="primary", use_container_width=True):
        sample = pd.DataFrame([[temperature, vibration, rpm, torque]], columns=SENSOR_COLUMNS)
        prediction = int(best_model.predict(sample)[0])
        probabilities = best_model.predict_proba(sample)[0]
        label = FAULT_LABELS[prediction]
        confidence = float(np.max(probabilities)) * 100
        failure = prediction != 0

        if failure:
            st.error(f"⚠️ Possible fault detected: **{label}**")
            st.write("The model classifies these readings as a potential machine fault. Arrange an inspection; this is not a definitive diagnosis.")
        else:
            st.success("✅ The machine is classified as **Normal** based on the entered readings.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Failure prediction", "Likely" if failure else "Not indicated")
        m2.metric("Predicted condition", label)
        m3.metric("Model confidence", f"{confidence:.1f}%")

        probability_df = pd.DataFrame({"Fault category": FAULT_LABELS, "Probability (%)": probabilities * 100})
        st.write("**Class probabilities**")
        st.bar_chart(probability_df.set_index("Fault category"))

    st.caption(f"Prediction model: {best_name}. Confidence is the model's estimated class probability, not a guarantee.")

with tab2:
    st.subheader("Performance comparison")
    metric_df = pd.DataFrame(metrics).T
    st.dataframe(metric_df.style.format("{:.3f}"), use_container_width=True)
    st.bar_chart(metric_df[["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]])
    st.success(f"Selected model: {best_name} (highest test-set macro F1-score among the compared models).")
    st.subheader("Confusion matrix — selected model")
    cm = results["confusion_matrices"][best_name]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=FAULT_LABELS, yticklabels=FAULT_LABELS, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(f"{best_name} confusion matrix")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Bayesian hyperparameter optimization")
    st.write("Optuna uses a Tree-structured Parzen Estimator (TPE) sampler to explore Gradient Boosting hyperparameters and maximize validation macro F1-score.")
    st.json(results["best_params"])

with tab3:
    st.subheader("Synthetic sensor dataset")
    st.write(f"Dataset contains **{len(data):,} rows** and four sensor features plus two target columns.")
    st.dataframe(data.head(20), use_container_width=True)
    counts = data["fault_type"].value_counts().reindex(FAULT_LABELS)
    st.write("**Class distribution**")
    st.bar_chart(counts)
    st.write("**Sensor summary**")
    st.dataframe(data[SENSOR_COLUMNS].describe().T, use_container_width=True)

with tab4:
    st.subheader("How this project works")
    st.markdown("""
1. **Synthetic data generation:** Creates realistic example telemetry for normal operation and three fault categories.
2. **Preprocessing:** Splits data into training and test sets. Standardizes sensor features for SVM.
3. **Model training:** Trains SVM with an RBF kernel, AdaBoost, and Gradient Boosting.
4. **Bayesian optimization:** Optuna searches Gradient Boosting hyperparameters using validation macro F1-score.
5. **Evaluation:** Compares accuracy, macro precision, macro recall, macro F1-score, and confusion matrices.
6. **Prediction:** The selected classifier predicts Normal, Bearing Fault, Thermal Fault, or Power Fault. Any non-normal class is treated as a predicted failure.
    """)
    st.warning("Educational prototype only. Real predictive maintenance requires validated, representative machine data, time-aware evaluation, and deployment-specific safety checks.")
    st.write("**Syllabus mapping**")
    st.markdown("- Unit 3: Non-linear SVM with RBF kernel, AdaBoost, Gradient Boosting\n- Unit 5: Bayesian hyperparameter optimization")
