import streamlit as st
import pandas as pd
import pickle

# Load saved files
model = pickle.load(open('house_model.pkl', 'rb'))
sc = pickle.load(open('scaler1.pkl', 'rb'))
columns = pickle.load(open('columns1.pkl', 'rb'))

st.set_page_config(page_title="EstateIQ", page_icon="🏠")

st.title("🏠 EstateIQ")
st.subheader("Bengaluru House Price Prediction")
st.write("Enter your property details to estimate its price.")

# Extract locations from encoded column names
locations = sorted([
    col.replace('location_', '', 1)
    for col in columns
    if col.startswith('location_')
])

# User input
location = st.selectbox(
    "Property Location", locations,
    help="Select the locality in Bengaluru."
)

sqft = st.number_input(
    "Total Area (Square Feet)",
    min_value=300.0, value=1200.0,
    help="Total area of the property in square feet."
)

bhk = st.number_input(
    "Number of Bedrooms (BHK)",
    min_value=1, value=2,
    help="BHK stands for Bedroom, Hall and Kitchen."
)

bath = st.number_input(
    "Number of Bathrooms", min_value=1, value=2
)

balcony = st.number_input(
    "Number of Balconies", min_value=0, value=1
)

if st.button("Predict Property Price", type="primary"):

    if sqft / bhk < 300 or bath > bhk + 2:
        st.warning("Please enter realistic property details.")
        st.stop()

    # Convert input into DataFrame
    data = pd.DataFrame([{
        'location': location,
        'total_sqft': sqft,
        'bhk': bhk,
        'bath': bath,
        'balcony': balcony
    }])

    # One-Hot Encoding
    data = pd.get_dummies(data, dtype=int)
    data = data.reindex(columns=columns, fill_value=0)

    # Feature Scaling
    cols = list(sc.feature_names_in_)
    data[cols] = sc.transform(data[cols])

    # Prediction
    price = model.predict(data)[0]

    st.success(f"Estimated Property Price: ₹{price:,.2f} Lakh")

    st.caption(
        "This is a machine learning estimate based on "
        "historical data, not a current market valuation."
    )

st.divider()
st.caption("Developed by Raghav Maheshwari")