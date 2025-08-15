import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ------------------- APP CONFIGURATION -------------------
st.set_page_config(
    page_title="Titanic Survival Explorer", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------- LOAD DATA AND MODEL -------------------
@st.cache_data
def load_data():
    """Load Titanic training dataset."""
    return pd.read_csv("train.csv")

@st.cache_resource
def load_model():
    """Load pre-trained Random Forest model."""
    try:
        return joblib.load("model.pkl")
    except FileNotFoundError:
        st.error("Could not find 'model.pkl'. Please place the model file in the app folder.")
        st.stop()

data = load_data()
model = load_model()

# ------------------- NAVIGATION -------------------
# Instead of radio buttons, let's use a selectbox in the sidebar
st.sidebar.title("Navigation Panel")
page = st.sidebar.selectbox(
    "Choose a section to explore:",
    ["Explore Data", "Visual Insights", "Predict Survival", "Model Stats"]
)

st.title("Titanic Survival Explorer")
st.write("Interactively explore the Titanic dataset and predict passenger survival chances.")

# ------------------- DATA EXPLORATION -------------------
if page == "Explore Data":
    st.subheader("Quick Dataset Overview")
    st.write(f"The dataset has **{data.shape[0]} rows** and **{data.shape[1]} columns**.")
    st.write("Columns available:", list(data.columns))
    
    st.write("Peek at the first few rows of the dataset:")
    st.dataframe(data.head())

    # ------------------- FILTER OPTIONS -------------------
    st.subheader("Filter the Data")
    pclass_filter = st.selectbox("Passenger Class (0 = All)", [0, 1, 2, 3], index=0)
    sex_filter = st.selectbox("Sex Filter", ["all", "male", "female"], index=0)

    filtered_data = data.copy()
    if pclass_filter != 0:
        filtered_data = filtered_data[filtered_data["Pclass"] == pclass_filter]
    if sex_filter != "all":
        filtered_data = filtered_data[filtered_data["Sex"] == sex_filter]

    st.write("Filtered Dataset Preview:")
    st.dataframe(filtered_data)

# ------------------- VISUALIZATION -------------------
elif page == "Visual Insights":
    st.subheader("Survival Counts Across Classes")
    fig1, ax1 = plt.subplots()
    sns.countplot(x="Pclass", hue="Survived", data=data, ax=ax1)
    ax1.set_title("How Survival Varies by Passenger Class")
    st.pyplot(fig1)

    st.subheader("Passenger Age Distribution")
    fig2, ax2 = plt.subplots()
    sns.histplot(data["Age"].dropna(), bins=30, kde=True, ax=ax2)
    ax2.set_title("Distribution of Passenger Ages")
    st.pyplot(fig2)

    st.subheader("Fare vs Age Colored by Survival")
    fig3, ax3 = plt.subplots()
    sns.scatterplot(x="Fare", y="Age", hue="Survived", data=data, ax=ax3)
    ax3.set_title("Fare vs Age")
    st.pyplot(fig3)

# ------------------- MODEL PREDICTION -------------------
elif page == "Predict Survival":
    st.subheader("Input Passenger Details to Predict Survival")
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3])
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.number_input("Age", min_value=0, max_value=100, value=30)
        sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
    
    with col2:
        parch = st.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
        fare = st.number_input("Ticket Fare", min_value=0.0, max_value=500.0, value=32.0)
        embarked = st.selectbox("Embarkation Port", ["C", "Q", "S"])

    # Encode categorical features
    sex_male = 1 if sex == "male" else 0
    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    passenger_data = pd.DataFrame({
        "Pclass": [pclass],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Sex_male": [sex_male],
        "Embarked_Q": [embarked_Q],
        "Embarked_S": [embarked_S]
    })

    if st.button("Check Survival Chance"):
        result = model.predict(passenger_data)[0]
        confidence = model.predict_proba(passenger_data)[0][result]

        if result == 1:
            st.success(f"Passenger likely survived ✅ | Confidence: {confidence:.2f}")
        else:
            st.error(f"Passenger likely did not survive ❌ | Confidence: {confidence:.2f}")

# ------------------- MODEL PERFORMANCE -------------------
elif page == "Model Stats":
    st.subheader("Model Accuracy Overview")
    rf_accuracy = 0.8212
    st.metric("Random Forest Accuracy", f"{rf_accuracy*100:.2f}%")

    st.subheader("Confusion Matrix Visualization")
    rf_conf_matrix = [[91, 14], [18, 56]]
    fig4, ax4 = plt.subplots()
    sns.heatmap(rf_conf_matrix, annot=True, fmt="d", cmap="coolwarm", ax=ax4)
    ax4.set_xlabel("Predicted Label")
    ax4.set_ylabel("Actual Label")
    st.pyplot(fig4)

st.markdown("---")
st.caption("Titanic Survival Explorer | Streamlit App")
