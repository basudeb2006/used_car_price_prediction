import streamlit as st
import numpy as np
import pickle

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================
# Custom CSS for Styling
# ==============================
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    font-size:40px;
    font-weight:bold;
    color:#1f77b4;
    text-align:center;
}

.subtitle {
    font-size:18px;
    text-align:center;
    color:gray;
}

.card {
    background-color:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 0px 10px rgba(0,0,0,0.1);
}

.result {
    font-size:30px;
    font-weight:bold;
    color:green;
    text-align:center;
}

</style>
""", unsafe_allow_html=True)

# ==============================
# Load Model (Cached)
# ==============================
@st.cache_resource
def load_model():
    model = pickle.load(open("models/best_model.pkl", "rb"))
    return model

model = load_model()

# ==============================
# Sidebar
# ==============================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/741/741407.png", width=120)

st.sidebar.title("About")

st.sidebar.info(
"""
This app predicts the resale price of a used car using Machine Learning.

Model Used:
- Random Forest Regression

Developed using:
- Python
- Scikit-learn
- Streamlit
"""
)

# ==============================
# Title Section
# ==============================
st.markdown('<p class="title">🚗 Used Car Price Prediction</p>', unsafe_allow_html=True)

st.markdown('<p class="subtitle">Enter your car details to predict resale value instantly</p>', unsafe_allow_html=True)

st.write("")

# ==============================
# Layout in Columns
# ==============================
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    present_price = st.number_input("💰 Present Price (lakhs)", 0.0, 100.0, step=0.1)

    kms_driven = st.number_input("🛣️ Kms Driven", 0, 500000, step=500)

    owner = st.selectbox("👤 Number of Owners", [0,1,2,3])

    car_age = st.number_input("📅 Car Age (years)", 0, 30, step=1)

    st.markdown('</div>', unsafe_allow_html=True)


with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    fuel_type = st.selectbox("⛽ Fuel Type", ["Petrol","Diesel","CNG"])

    seller_type = st.selectbox("🏪 Seller Type", ["Dealer","Individual"])

    transmission = st.selectbox("⚙️ Transmission", ["Manual","Automatic"])

    st.write("")
    st.write("")

    predict_button = st.button("🔍 Predict Price", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ==============================
# Encoding
# ==============================
fuel_map = {"Petrol":0,"Diesel":1,"CNG":2}
seller_map = {"Dealer":0,"Individual":1}
transmission_map = {"Manual":0,"Automatic":1}

fuel = fuel_map[fuel_type]
seller = seller_map[seller_type]
trans = transmission_map[transmission]

# ==============================
# Prediction
# ==============================
if predict_button:

    input_data = np.array([[present_price,kms_driven,owner,fuel,seller,trans,car_age]])

    prediction = model.predict(input_data)[0]

    prediction = max(0, prediction)
    prediction = min(prediction, present_price*0.95)

    st.write("")
    st.markdown(
        f'<p class="result">💰 Predicted Price: ₹ {prediction:.2f} lakhs</p>',
        unsafe_allow_html=True
    )

# ==============================
# Footer
# ==============================
st.write("")
st.write("")

st.markdown("---")

st.markdown(
"<center>Developed using Machine Learning and Streamlit</center>",
unsafe_allow_html=True
)