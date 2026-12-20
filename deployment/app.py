import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Campaign Planner", layout="wide")
st.header("Wellness Campaign Planner")
st.write("Evaluate a customer profile using the gradient-boosted purchase model.")
@st.cache_resource
def load_bundle():
    directory = Path(__file__).parent
    return joblib.load(directory / "model.joblib"), json.loads((directory / "model_metadata.json").read_text())

with st.sidebar:
    st.subheader("Customer characteristics")
    values = {}
    values["Age"] = st.slider("Age", 18, 100, 36)
    values["CityTier"] = st.radio("City tier", [1, 2, 3], horizontal=True)
    values["Occupation"] = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    values["Designation"] = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    values["MonthlyIncome"] = st.number_input("Gross monthly income", min_value=0, value=22418)
    values["MaritalStatus"] = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    values["Passport"] = int(st.toggle("Passport"))
    values["OwnCar"] = int(st.toggle("Own car"))
with st.form("travel"):
    st.subheader("Known travel preferences")
    a, b = st.columns(2)
    values["NumberOfPersonVisiting"] = a.number_input("Travel party size", 1, 10, 3)
    values["NumberOfChildrenVisiting"] = b.number_input("Children under five", 0, 3, 1)
    values["PreferredPropertyStar"] = a.radio("Hotel preference", [3, 4, 5], horizontal=True)
    values["NumberOfTrips"] = b.number_input("Trips per year", 0, 50, 3)
    run = st.form_submit_button("Score customer")
if run:
    if values["NumberOfChildrenVisiting"] > values["NumberOfPersonVisiting"]:
        st.error("The child count cannot exceed the travel party.")
    else:
        model, info = load_bundle()
        inputs = pd.DataFrame([values], columns=info["features"])
        score = float(model.predict_proba(inputs)[0, 1])
        st.metric("Purchase propensity score", f"{score:.1%}")
        st.progress(score)
        st.write(f"Reference classification: {'likely' if score >= info['threshold'] else 'not likely'}")
        st.caption("Ranking signal only. Actual Wellness conversion requires prospective validation.")
