import streamlit as st
import pandas as pd
import joblib

# Load model and encoders
model = joblib.load('model.pkl')
le_gender = joblib.load('le_gender.pkl')
le_blood = joblib.load('le_blood.pkl')
le_admission = joblib.load('le_admission.pkl')
le_test = joblib.load('le_test.pkl')
le_disease = joblib.load('le_disease.pkl')

# Load dataset
df = pd.read_csv('Healthcare_dataset.csv')

st.title("Healthcare Diagnosis Prediction System")
st.write("Enter patient details below")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    blood = st.selectbox("Blood Type", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])

with col2:
    bill = st.number_input("Billing Amount ($)", min_value=0, value=5000)
    admission = st.selectbox("Admission Type", ["Emergency", "Urgent", "Elective"])
    test = st.selectbox("Test Results", ["Normal", "Abnormal", "Inconclusive"])

if st.button("Predict"):
    # Convert to numbers
    gender_num = 0 if gender == "Male" else 1
    blood_num = le_blood.transform([blood])[0]
    admission_num = le_admission.transform([admission])[0]
    test_num = le_test.transform([test])[0]
    
    # Prepare input
    input_data = pd.DataFrame([[age, bill, gender_num, blood_num, admission_num, test_num]],
                              columns=['Age', 'Billing Amount', 'Gender', 'Blood Type', 
                                       'Admission Type', 'Test Results'])
    
    # Predict
    prediction = model.predict(input_data)[0]
    disease = le_disease.inverse_transform([prediction])[0]
    
    # Show result
    st.success(f"Predicted Disease: {disease}")
    
    # Find similar patients
    similar = df[(df['Age'].between(age-10, age+10)) & 
                  (df['Gender'] == gender) &
                  (df['Test Results'] == test)]
    
    if len(similar) > 0:
        st.subheader("Similar Patient Records")
        show_cols = ['Age', 'Gender', 'Medical Condition', 'Test Results', 'Billing Amount']
        st.dataframe(similar[show_cols].head(10))

st.write("Note: AI prediction tool. Consult doctor for final diagnosis.")