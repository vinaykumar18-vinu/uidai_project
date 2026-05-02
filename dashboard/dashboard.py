import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    try:
        path = "data/cleaned/enrolment_cleaned.csv"  # your original path
        df = pd.read_csv(path)
        return df

    except Exception as e:
        st.warning("⚠️ Dataset not found. Showing demo data instead.")

        # Demo fallback data
        df = pd.DataFrame({
            "State": ["Karnataka", "Maharashtra", "Tamil Nadu"],
            "Enrolment": [1000000, 1500000, 1200000],
            "Usage": [800000, 1100000, 900000]
        })
        return df