import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Mobile Price Predictor", page_icon="📱", layout="wide")

st.title("📱 Mobile Price Range Prediction")
st.write("Enter the mobile specifications below to predict its price category using a Random Forest model.")

DATASET_PATH = "Mobile_Price_Range_100_Records.csv"
TARGET = "Price_Range"
PRICE_LABELS = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Very High"
}

@st.cache_data
def load_data():
    data = pd.read_csv(DATASET_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"The dataset must contain a '{TARGET}' column.")
    return data

@st.cache_resource
def train_model(data):
    X = data.drop(columns=[TARGET]).copy()
    y = data[TARGET].copy()

    # This app expects numeric mobile specification columns, as in the notebook.
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    y = pd.to_numeric(y, errors="coerce")

    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows].astype(int)

    if X.empty or X.shape[1] == 0:
        raise ValueError("The dataset has no usable feature columns.")
    if y.nunique() < 2:
        raise ValueError("The target column must contain at least two price categories.")

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if y.value_counts().min() >= 2 else None
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, X, accuracy

try:
    data = load_data()
    model, X, accuracy = train_model(data)
except FileNotFoundError:
    st.error(
        f"Dataset not found. Place **{DATASET_PATH}** in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not prepare the model: {error}")
    st.stop()

st.metric("Model accuracy on test data", f"{accuracy:.1%}")
st.caption("Accuracy is calculated from the dataset's 20% test split; results depend on the dataset.")

st.subheader("Enter mobile specifications")
st.write("Adjust the values for your mobile. The input ranges are based on the dataset.")

with st.form("mobile_details"):
    user_values = {}
    columns = st.columns(2)

    for index, feature in enumerate(X.columns):
        series = X[feature].dropna()
        minimum = float(series.min())
        maximum = float(series.max())
        default = float(series.median())

        # Use a number input so the app also works with features that are not whole numbers.
        with columns[index % 2]:
            user_values[feature] = st.number_input(
                feature.replace("_", " "),
                min_value=minimum,
                max_value=maximum,
                value=min(max(default, minimum), maximum),
                step=1.0 if float(minimum).is_integer() and float(maximum).is_integer() else 0.1
            )

    submitted = st.form_submit_button("Predict Price Range", type="primary")

if submitted:
    input_data = pd.DataFrame([user_values], columns=X.columns)
    prediction = int(model.predict(input_data)[0])
    label = PRICE_LABELS.get(prediction, f"Category {prediction}")

    st.success(f"Predicted Mobile Price Range: **{label}**")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        st.subheader("Prediction confidence")
        for category, probability in zip(model.classes_, probabilities):
            category_name = PRICE_LABELS.get(int(category), f"Category {category}")
            st.write(f"{category_name}: {probability:.1%}")
            st.progress(float(probability))

with st.expander("About this project"):
    st.write(
        "This app trains a Random Forest Classifier using the mobile specifications "
        "in the supplied CSV dataset. The target column is Price_Range: "
        "0 = Low, 1 = Medium, 2 = High, and 3 = Very High."
    )
