import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set page config
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="",
    layout="wide"
)

# Title and description
st.title("Heart Disease Prediction App")
st.markdown("---")
st.write("This app predicts the likelihood of heart disease based on various health parameters.")

# Load the models
@st.cache_resource
def load_models():
    try:
        with open("heart_disease_models.pkl", "rb") as file:
            loaded_data = pickle.load(file)
        
        if isinstance(loaded_data, dict):
            st.success(f"Loaded {len(loaded_data)} models: {list(loaded_data.keys())}")
            return loaded_data
        else:
            st.error("Expected a dictionary of models but got a different format.")
            return None
            
    except FileNotFoundError:
        st.error("Model file 'heart_disease_models.pkl' not found. Please ensure the file is in the same directory.")
        return None
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None

models_dict = load_models()

if models_dict is not None:
    # Model selection
    st.subheader("Model Selection")
    selected_model_name = st.selectbox(
        "Choose a model for prediction:",
        options=list(models_dict.keys()),
        help="Select which machine learning model to use for prediction"
    )
    
    selected_model = models_dict[selected_model_name]
    st.info(f"Using **{selected_model_name}** model for prediction")
    
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        
        # Categorical features
        sex = st.selectbox(
            "Sex",
            options=["M", "F"],
            help="Biological sex"
        )
        
        chest_pain_type = st.selectbox(
            "Chest Pain Type",
            options=["ATA", "NAP", "ASY", "TA"],
            help="ATA: Atypical Angina, NAP: Non-Anginal Pain, ASY: Asymptomatic, TA: Typical Angina"
        )
        
        resting_ecg = st.selectbox(
            "Resting ECG",
            options=["Normal", "ST", "LVH"],
            help="Normal: Normal, ST: ST-T wave abnormality, LVH: Left ventricular hypertrophy"
        )
        
        exercise_angina = st.selectbox(
            "Exercise Induced Angina",
            options=["N", "Y"],
            help="Y: Yes, N: No"
        )
        
        st_slope = st.selectbox(
            "ST Slope",
            options=["Up", "Flat", "Down"],
            help="The slope of the peak exercise ST segment"
        )
    
    with col2:
        st.subheader("Health Metrics")
        
        # Numerical features
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50,
            help="Age in years"
        )
        
        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=0,
            max_value=300,
            value=120,
            help="Resting blood pressure in mm Hg"
        )
        
        cholesterol = st.number_input(
            "Cholesterol",
            min_value=0,
            max_value=1000,
            value=200,
            help="Serum cholesterol in mg/dl"
        )
        
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar",
            options=[0, 1],
            help="1: if FastingBS > 120 mg/dl, 0: otherwise"
        )
        
        max_hr = st.number_input(
            "Maximum Heart Rate",
            min_value=0,
            max_value=250,
            value=150,
            help="Maximum heart rate achieved"
        )
        
        oldpeak = st.number_input(
            "Oldpeak",
            min_value=-10.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            help="ST depression induced by exercise relative to rest"
        )
    
    # Prediction button
    st.markdown("---")
    
    if st.button("Predict Heart Disease Risk", type="primary"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'Age': [age],
            'Sex': [sex],
            'ChestPainType': [chest_pain_type],
            'RestingBP': [resting_bp],
            'Cholesterol': [cholesterol],
            'FastingBS': [fasting_bs],
            'RestingECG': [resting_ecg],
            'MaxHR': [max_hr],
            'ExerciseAngina': [exercise_angina],
            'Oldpeak': [oldpeak],
            'ST_Slope': [st_slope]
        })
        
        try:
            # Make prediction using selected model
            prediction = selected_model.predict(input_data)[0]
            prediction_proba = selected_model.predict_proba(input_data)[0] if hasattr(selected_model, 'predict_proba') else None
            
            # Display results
            st.markdown("---")
            st.subheader("Prediction Results")
            st.info(f"**Model Used:** {selected_model_name}")
            
            if prediction == 1:
                st.error("High Risk of Heart Disease")
                st.write("The model indicates a higher likelihood of heart disease. Please consult with a healthcare professional for proper medical evaluation.")
            else:
                st.success("Low Risk of Heart Disease")
                st.write("The model indicates a lower likelihood of heart disease. However, regular health check-ups are still recommended.")
            
            if prediction_proba is not None:
                st.subheader("Confidence Scores")
                col3, col4 = st.columns(2)
                
                with col3:
                    st.metric(
                        "No Heart Disease", 
                        f"{prediction_proba[0]:.2%}",
                        help="Probability of not having heart disease"
                    )
                
                with col4:
                    st.metric(
                        "Heart Disease", 
                        f"{prediction_proba[1]:.2%}",
                        help="Probability of having heart disease"
                    )
            
            # Show input summary
            with st.expander("Input Summary"):
                st.write("**Personal Information:**")
                st.write(f"- Age: {age} years")
                st.write(f"- Sex: {sex}")
                st.write(f"- Chest Pain Type: {chest_pain_type}")
                st.write(f"- Resting ECG: {resting_ecg}")
                st.write(f"- Exercise Angina: {exercise_angina}")
                st.write(f"- ST Slope: {st_slope}")
                
                st.write("**Health Metrics:**")
                st.write(f"- Resting Blood Pressure: {resting_bp} mm Hg")
                st.write(f"- Cholesterol: {cholesterol} mg/dl")
                st.write(f"- Fasting Blood Sugar: {'> 120 mg/dl' if fasting_bs == 1 else '≤ 120 mg/dl'}")
                st.write(f"- Maximum Heart Rate: {max_hr} bpm")
                st.write(f"- Oldpeak: {oldpeak}")
                
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.write("Please check that your input values are valid and the model is compatible.")