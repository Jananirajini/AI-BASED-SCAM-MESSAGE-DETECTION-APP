"""
AI-Based Scam Message Detection App (Streamlit).
Analyzes SMS, email, or chat messages for scam/phishing risk using a local
TF-IDF + scikit-learn classifier combined with interpretable red-flag rules.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

from src.detector import ScamDetector, load_sample_data

st.set_page_config(
    page_title="AI Scam Message Detector",
    page_icon="🛡️",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "sample_messages.csv"


@st.cache_resource
def train_cached_detector(model_type: str, csv_mtime: float, custom_csv_bytes: bytes | None = None):
    """Train and cache the scam detector for responsive interactive scoring."""
    if custom_csv_bytes is not None:
        from io import BytesIO
        df = pd.read_csv(BytesIO(custom_csv_bytes))
    else:
        df = load_sample_data(DATA_PATH)

    detector = ScamDetector(model_type=model_type)
    eval_result = detector.fit(df)
    return detector, eval_result, df


def main() -> None:
    st.title("🛡️ AI-Based Scam Message Detector")
    st.caption("Local NLP + heuristic phishing analyzer — runs 100% offline with no API keys.")

    # Sidebar controls
    with st.sidebar:
        st.header("Model Settings")
        model_choice = st.selectbox(
            "Classifier",
            options=["logistic_regression", "naive_bayes"],
            format_func=lambda x: "Logistic Regression (Balanced)" if x == "logistic_regression" else "Multinomial Naive Bayes",
        )
        uploaded_file = st.file_uploader("Optional: Upload training CSV (`message`, `label`)", type=["csv"])
        custom_bytes = uploaded_file.getvalue() if uploaded_file is not None else None

        csv_mtime = DATA_PATH.stat().st_mtime if DATA_PATH.exists() else 0.0
        try:
            detector, eval_result, train_df = train_cached_detector(model_choice, csv_mtime, custom_bytes)
        except Exception as exc:
            st.error(f"Failed to load/train dataset: {exc}")
            st.stop()

        st.divider()
        st.metric("Holdout Accuracy", f"{eval_result.accuracy:.1%}")
        st.metric("Scam F1-Score", f"{eval_result.f1_scam:.2f}")
        st.caption(f"Training rows: {len(train_df)}")

    tab_single, tab_batch, tab_metrics = st.tabs(["Single Message Check", "Batch CSV Scan", "Model Performance"])

    with tab_single:
        presets = {
            "Select a sample...": "",
            "Bank KYC Phishing": "URGENT: Your KYC is pending. Update PAN link within 2 hours or account will be blocked at http://bit.ly/kyc-fix",
            "Crypto Giveaway": "Crypto giveaway: Send 0.1 BTC to receive 0.5 BTC back instantly! Limited slots.",
            "Legitimate Meeting": "Hey, are we still meeting for coffee at 4 PM today?",
        }
        chosen_preset = st.selectbox("Quick test presets", list(presets.keys()))
        default_text = presets[chosen_preset] if chosen_preset != "Select a sample..." else ""

        message_input = st.text_area(
            "Paste SMS, WhatsApp, or email text",
            value=default_text,
            height=140,
            placeholder="e.g., Your package delivery failed. Pay $3.99 customs fee at http://...",
        )

        if st.button("Analyze Message", type="primary"):
            result = detector.predict_message(message_input)
            prob = float(result["scam_probability"])

            col1, col2, col3 = st.columns(3)
            col1.metric("Verdict", str(result["verdict"]))
            col2.metric("Scam Risk Score", f"{prob:.1%}")
            col3.metric("Risk Level", str(result["risk_level"]))

            st.progress(min(max(prob, 0.0), 1.0))

            flags = result["flags"]
            if flags:
                st.subheader("Detected Red Flags")
                st.dataframe(pd.DataFrame(flags), use_container_width=True, hide_index=True)
            else:
                st.info("No explicit heuristic red flags matched.")

    with tab_batch:
        st.write("Upload a CSV with a `message` column to score multiple messages at once.")
        batch_file = st.file_uploader("Upload CSV for batch scoring", type=["csv"], key="batch_uploader")
        if batch_file is not None:
            batch_df = pd.read_csv(batch_file)
            if "message" not in batch_df.columns:
                st.error("Uploaded CSV must include a `message` column.")
            else:
                scored_rows = []
                for msg in batch_df["message"].astype(str):
                    res = detector.predict_message(msg)
                    scored_rows.append({
                        "message": msg,
                        "verdict": res["verdict"],
                        "scam_probability": round(float(res["scam_probability"]), 3),
                        "red_flag_count": len(res["flags"]),
                    })
                out_df = pd.DataFrame(scored_rows)
                st.dataframe(out_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Scored CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="scam_scan_results.csv",
                    mime="text/csv",
                )

    with tab_metrics:
        st.subheader(f"Evaluation — {eval_result.model_name}")
        cm_df = pd.DataFrame(
            eval_result.confusion_mat,
            index=["Actual Legitimate", "Actual Scam"],
            columns=["Pred Legitimate", "Pred Scam"],
        )
        st.write("**Confusion Matrix**")
        st.dataframe(cm_df, use_container_width=True)
        st.write("**Classification Report**")
        st.code(eval_result.report_text, language="text")


if __name__ == "__main__":
    main()
