# Placement Prediction App

A simple **Machine Learning web app** that predicts whether a student will get placed or not based on their **CGPA** and **IQ** using **Logistic Regression**.  
The web interface is built with **Streamlit**.

---

## Features
- Logistic Regression model trained on placement dataset  
- StandardScaler applied for feature scaling  
- Interactive web interface using Streamlit  
- Predicts **Yes / No** placement outcome  

---

## Project Structure
Project 3/
│── placement.csv # Dataset
│── train_model.py # Model training script
│── app.py # Streamlit app
│── Logistic_regression_model.pkl # Saved ML model
│── features_scaler.pkl # Saved scaler
│── README.md # Project documentation

yaml
Copy code

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/hamza-amjad10/Placement-Predictor.git
   cd Placement-Predictor
Create and activate virtual environment (optional but recommended):


python -m venv venv
venv\Scripts\activate    # For Windows
source venv/bin/activate # For Mac/Linux




1️⃣ Train the Model
Run the training script to generate the model and scaler files:


python train_model.py
2️⃣ Run the Streamlit App


streamlit run app.py
Open your browser at http://localhost:8501/ to access the app.


📊 Example Prediction
Input:

CGPA = 7.2

IQ = 130

Output:
👉 Yes Placement 🎉

📌 Requirements
Python 3.8+

pandas

numpy

scikit-learn

joblib

streamlit

You can install them with:


pip install pandas numpy scikit-learn joblib streamlit
📜 License
This project is open-source and free to use.
