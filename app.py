"""
app.py
======
PART 3: STREAMLIT WEB INTERFACE

A simple web form that calls the local FastAPI prediction API
(http://localhost:8000/predict) and displays the predicted price.

RUN:
    streamlit run app.py

Make sure api.py (uvicorn) is running on port 8000 FIRST.
"""

import json
from pathlib import Path

import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"
LOCATIONS_PATH = Path(__file__).resolve().parent / "locations.json"

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏠")

st.title("🏠 Real Estate Price Predictor")
st.write("Fill in the apartment details below and click **Predict Price**.")

# ----------------------------------------------------------------------
# Load location options (from locations.json, with a fallback list)
# ----------------------------------------------------------------------
DEFAULT_LOCATIONS = ["Downtown", "Suburb", "City Center", "Riverside"]

if LOCATIONS_PATH.exists():
    try:
        with open(LOCATIONS_PATH) as f:
            location_options = json.load(f)
        if not location_options:
            location_options = DEFAULT_LOCATIONS
    except Exception:
        location_options = DEFAULT_LOCATIONS
else:
    location_options = DEFAULT_LOCATIONS

# ----------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------
with st.form("prediction_form"):
    location = st.selectbox("Location", options=location_options)

    size = st.number_input(
        "Size (sq ft)",
        min_value=1.0,
        max_value=100000.0,
        value=850.0,
        step=10.0,
    )

    view_choice = st.radio("Does it have a view?", options=["No", "Yes"], horizontal=True)
    view = 1 if view_choice == "Yes" else 0

    submitted = st.form_submit_button("Predict Price")

# ----------------------------------------------------------------------
# Call the API and display the result
# ----------------------------------------------------------------------
if submitted:
    payload = {"view": view, "size": size, "location": location}

    try:
        response = requests.post(API_URL, json=payload, timeout=5)

        if response.status_code == 200:
            data = response.json()
            st.success(f"### Predicted Price: {data['predicted_price_formatted']}")
            st.caption(f"Model used: {data['model_used']}")
        else:
            # API responded but with an error (e.g. validation error)
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            st.error(f"API returned an error (status {response.status_code}):\n\n{detail}")

    except requests.exceptions.ConnectionError:
        st.error(
            "**Could not connect to the prediction API.**\n\n"
            "Make sure the API is running first:\n\n"
            "```\nuvicorn api:app --reload --port 8000\n```\n\n"
            "Then refresh this page and try again."
        )
    except requests.exceptions.Timeout:
        st.error("The API took too long to respond. Please try again.")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")

st.divider()
st.caption(
    "This app sends your inputs to the local prediction API at "
    f"`{API_URL}`. Make sure `api.py` is running (see deployment instructions)."
)
