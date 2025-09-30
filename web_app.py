import streamlit as st
import pandas as pd
import numpy as np
import joblib

model=joblib.load("Logistic_regression_model.pkl")
scaler=joblib.load("features_scaler.pkl")

st.title("Placement Prediction App")

Cgpa= st.number_input("Enter your Cgpa:", min_value=0.1,max_value=10.0,step=0.1)
Iq=st.number_input("Enter your Iq: ", min_value=50,max_value=200,step=1)

if st.button("Predict Placement"):
    data=np.array([[Cgpa,Iq]])
    scaler_data=scaler.transform(data)
    prediction=model.predict(scaler_data)
    mapping={0:"No",1:"Yes"}
    result=mapping[prediction[0]]
    st.write(f" {result} placement ")