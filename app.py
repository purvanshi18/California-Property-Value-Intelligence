import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ----------------------------
# Page Config
# ----------------------------

st.set_page_config(
    page_title="California Property Value Intelligence",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California Property Value Intelligence")
st.write("Predict California House Prices using Machine Learning.")

# ----------------------------
# Load Dataset
# ----------------------------

@st.cache_data
def load_data():
    return pd.read_csv("housing dataset.csv")

df = load_data()

# ----------------------------
# Data Preprocessing
# ----------------------------

df = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True
)

X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# ----------------------------
# Train Test Split
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------
# Train Model
# ----------------------------

@st.cache_resource
def train_model():

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    score = r2_score(y_test, pred)

    return model, score

model, score = train_model()

st.success("✅ Model Trained Successfully")
st.metric("Model R² Score", f"{score:.3f}")

# ----------------------------
# Sidebar Inputs
# ----------------------------

st.sidebar.header("Enter Property Details")

longitude = st.sidebar.number_input(
    "Longitude",
    value=float(X["longitude"].mean())
)

latitude = st.sidebar.number_input(
    "Latitude",
    value=float(X["latitude"].mean())
)

housing_age = st.sidebar.slider(
    "Housing Median Age",
    1,
    52,
    25
)

total_rooms = st.sidebar.number_input(
    "Total Rooms",
    value=float(X["total_rooms"].mean())
)

total_bedrooms = st.sidebar.number_input(
    "Total Bedrooms",
    value=float(X["total_bedrooms"].mean())
)

population = st.sidebar.number_input(
    "Population",
    value=float(X["population"].mean())
)

households = st.sidebar.number_input(
    "Households",
    value=float(X["households"].mean())
)

median_income = st.sidebar.number_input(
    "Median Income",
    value=float(X["median_income"].mean())
)

ocean_proximity = st.sidebar.selectbox(
    "Ocean Proximity",
    [
        "<1H OCEAN",
        "INLAND",
        "NEAR BAY",
        "NEAR OCEAN",
        "ISLAND"
    ]
)

# ----------------------------
# Prepare Input
# ----------------------------

input_data = pd.DataFrame({
    "longitude":[longitude],
    "latitude":[latitude],
    "housing_median_age":[housing_age],
    "total_rooms":[total_rooms],
    "total_bedrooms":[total_bedrooms],
    "population":[population],
    "households":[households],
    "median_income":[median_income]
})

for col in X.columns:
    if "ocean_proximity" in col:
        input_data[col] = 0

if ocean_proximity != "<1H OCEAN":
    col = "ocean_proximity_" + ocean_proximity
    if col in input_data.columns:
        input_data[col] = 1

input_data = input_data[X.columns]

# ----------------------------
# Prediction
# ----------------------------

if st.sidebar.button("Predict Property Value"):

    prediction = model.predict(input_data)[0]

    st.subheader("🏠 Predicted Property Value")

    st.metric(
        "Estimated Price",
        f"${prediction:,.2f}"
    )

    st.map(
        pd.DataFrame({
            "lat":[latitude],
            "lon":[longitude]
        })
    )

# ----------------------------
# Feature Importance
# ----------------------------

st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature":X.columns,
    "Importance":model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(
    importance.set_index("Feature")
)

# ----------------------------
# Dataset
# ----------------------------

with st.expander("View Dataset"):
    st.dataframe(df.head())

with st.expander("Dataset Statistics"):
    st.dataframe(df.describe())