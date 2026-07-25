import streamlit as st
import pandas as pd
import joblib

model = joblib.load(r"C:\Users\sonia\Downloads\ml learning\advance\student_model.pkl")
scaler= joblib.load(r"C:\Users\sonia\Downloads\ml learning\advance\scaler.pkl")

st.title("student pass prediction")

  
try:
        study_hours = st.number_input("Enter study hours:", min_value=0.0, max_value=24.0)
        attendance = st.number_input("Enter attendance (%):", min_value=0.0, max_value=100.0)
        previous_score = st.number_input("Enter previous score:", min_value=0.0, max_value=100.0)
        assignments_completed = st.number_input("Enter assignments completed:", min_value=0, max_value=10)
        sleep_hours = st.number_input("Enter sleep hours:", min_value=0.0, max_value=24.0)

        if st.button("predict"):
            data = pd.DataFrame([{
                'study_hours': study_hours,
                'attendance': attendance,
                'previous_score': previous_score,
                'assignments_completed': assignments_completed,
                'sleep_hours': sleep_hours
            }])
            
            data_scaled = scaler.transform(data)
            
            data_scaled = pd.DataFrame(
                data_scaled,
                columns=data.columns
            )
            
            prediction = model.predict(data_scaled)[0]

            if prediction == 1:
                st.success("Prediction : PASS ✅")
            else:
                st.error("Prediction : FAIL ❌")
except Exception as e:
  print("An error occurred:", e)

# print("---------------predicted your result --------------")


# try:

#     study_hours = float(input("Enter study hours: "))
#     attendance = float(input("Enter attendance: "))
#     previous_score = float(input("Enter previous score: "))
#     assignments_completed = float(input("Enter assignments completed: "))
#     sleep_hours = float(input("Enter sleep hours: "))

#     user_input_df = pd.DataFrame([{
#         'study_hours': study_hours,
#         'attendance': attendance,
#         'previous_score': previous_score,
#         'assignments_completed': assignments_completed,
#         'sleep_hours': sleep_hours
#     }])

#     user_input_scaled = scaler.transform(user_input_df)
    
#     user_input_scaled=pd.DataFrame(
#         user_input_scaled,
#         columns=features.columns
#     )
    
#     prediction = model.predict(user_input_scaled)[0]

#     if prediction == 1:
#         print("\nPrediction : PASS ✅")
#     else:
#         print("\nPrediction : FAIL ❌")

# except Exception as e:
#     print("An error occurred:", e)
        
    