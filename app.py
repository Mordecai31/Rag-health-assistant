import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json

# Set page config
st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="wide"
)

# Title and description
st.title("RAG-Enhanced Heart Disease Prediction")
st.markdown("---")
st.write("This app combines machine learning predictions with medical knowledge retrieval for comprehensive heart disease risk assessment.")

# Medical knowledge base for RAG
MEDICAL_KNOWLEDGE_BASE = [
    {
        "condition": "high_age_risk",
        "content": "Age is a significant risk factor for heart disease. Adults aged 65 and older are at higher risk due to arterial stiffening and accumulated cardiovascular stress over time.",
        "recommendations": ["Regular cardiac screening", "Monitor blood pressure closely", "Maintain active lifestyle appropriate for age"]
    },
    {
        "condition": "chest_pain_ata",
        "content": "Atypical angina presents with chest discomfort that may not follow classic patterns. It can still indicate coronary artery disease, especially in high-risk patients.",
        "recommendations": ["Stress testing may be needed", "Monitor symptoms closely", "Consider cardiac imaging"]
    },
    {
        "condition": "chest_pain_ta", 
        "content": "Typical angina is characterized by chest pain triggered by exertion and relieved by rest. This is a classic sign of coronary artery disease.",
        "recommendations": ["Immediate cardiac evaluation needed", "Avoid strenuous activity", "Consider medication for angina management"]
    },
    {
        "condition": "high_cholesterol",
        "content": "Elevated cholesterol levels contribute to atherosclerosis, where plaque builds up in arteries, increasing heart disease risk significantly.",
        "recommendations": ["Dietary modifications", "Consider statin therapy", "Regular lipid monitoring", "Increase physical activity"]
    },
    {
        "condition": "high_bp",
        "content": "Hypertension forces the heart to work harder, leading to left ventricular hypertrophy and increased risk of heart attack and stroke.",
        "recommendations": ["Blood pressure medication may be needed", "Reduce sodium intake", "Regular monitoring", "Stress management"]
    },
    {
        "condition": "exercise_angina",
        "content": "Exercise-induced angina indicates that the heart muscle isn't getting enough oxygen during physical activity, suggesting coronary artery disease.",
        "recommendations": ["Avoid intense exercise until cleared", "Cardiac stress test recommended", "Medication evaluation needed"]
    },
    {
        "condition": "abnormal_ecg",
        "content": "ECG abnormalities can indicate various heart conditions including previous heart attacks, arrhythmias, or structural heart disease.",
        "recommendations": ["Follow-up with cardiologist", "Additional cardiac testing", "Monitor symptoms closely"]
    },
    {
        "condition": "st_slope_flat_down",
        "content": "Flat or downsloping ST segments during exercise testing often indicate significant coronary artery disease and poor prognosis.",
        "recommendations": ["Urgent cardiology referral", "Consider cardiac catheterization", "Medication optimization"]
    },
    {
        "condition": "low_max_hr",
        "content": "Chronotropic incompetence (inability to reach target heart rate) may indicate heart disease or poor cardiovascular fitness.",
        "recommendations": ["Cardiac evaluation recommended", "Gradual exercise progression", "Monitor for other symptoms"]
    },
    {
        "condition": "high_oldpeak",
        "content": "Significant ST depression (high Oldpeak) during exercise indicates ischemia and substantial coronary artery disease risk.",
        "recommendations": ["Immediate cardiac evaluation", "Avoid strenuous activity", "Consider invasive testing"]
    }
]

# Load embedding model for RAG
@st.cache_resource
def load_embedding_model():
    try:
        return SentenceTransformer('all-MiniLM-L6-v2')
    except Exception as e:
        st.warning(f"Could not load embedding model: {e}. Using fallback method.")
        return None

# Create embeddings for knowledge base
@st.cache_data
def create_knowledge_embeddings(_embedding_model):
    if _embedding_model is None:
        return None
    
    knowledge_texts = [item["content"] for item in MEDICAL_KNOWLEDGE_BASE]
    embeddings = _embedding_model.encode(knowledge_texts)
    return embeddings

# Load models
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

def analyze_risk_factors(input_data):
    """Analyze input data to identify relevant risk factors for RAG retrieval"""
    risk_factors = []
    
    age = input_data['Age'].iloc[0]
    chest_pain = input_data['ChestPainType'].iloc[0]
    cholesterol = input_data['Cholesterol'].iloc[0]
    resting_bp = input_data['RestingBP'].iloc[0]
    exercise_angina = input_data['ExerciseAngina'].iloc[0]
    resting_ecg = input_data['RestingECG'].iloc[0]
    st_slope = input_data['ST_Slope'].iloc[0]
    max_hr = input_data['MaxHR'].iloc[0]
    oldpeak = input_data['Oldpeak'].iloc[0]
    
    # Identify risk factors
    if age >= 65:
        risk_factors.append("high_age_risk")
    if chest_pain == "ATA":
        risk_factors.append("chest_pain_ata")
    elif chest_pain == "TA":
        risk_factors.append("chest_pain_ta")
    if cholesterol > 240:
        risk_factors.append("high_cholesterol")
    if resting_bp > 140:
        risk_factors.append("high_bp")
    if exercise_angina == "Y":
        risk_factors.append("exercise_angina")
    if resting_ecg != "Normal":
        risk_factors.append("abnormal_ecg")
    if st_slope in ["Flat", "Down"]:
        risk_factors.append("st_slope_flat_down")
    if max_hr < 150:  # Age-adjusted target not reached
        risk_factors.append("low_max_hr")
    if oldpeak > 2.0:
        risk_factors.append("high_oldpeak")
    
    return risk_factors

def retrieve_relevant_knowledge(risk_factors, _embedding_model, knowledge_embeddings, top_k=3):
    """Retrieve relevant medical knowledge using RAG"""
    if not risk_factors or _embedding_model is None:
        return []
    
    # Create query from risk factors
    query = " ".join(risk_factors)
    query_embedding = _embedding_model.encode([query])
    
    # Calculate similarities
    similarities = cosine_similarity(query_embedding, knowledge_embeddings)[0]
    
    # Get top-k most relevant knowledge
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    
    relevant_knowledge = []
    for idx in top_indices:
        if similarities[idx] > 0.1:  # Threshold for relevance
            relevant_knowledge.append({
                "knowledge": MEDICAL_KNOWLEDGE_BASE[idx],
                "similarity": similarities[idx]
            })
    
    return relevant_knowledge

def generate_rag_explanation(prediction, prediction_proba, relevant_knowledge, risk_factors):
    """Generate explanation using retrieved knowledge"""
    explanation = []
    
    # Start with prediction
    risk_level = "high" if prediction == 1 else "low"
    confidence = prediction_proba[1] if prediction_proba is not None else "unknown"
    
    explanation.append(f"**Prediction Analysis:**")
    explanation.append(f"The model predicts a {risk_level} risk of heart disease.")
    
    if prediction_proba is not None:
        explanation.append(f"Confidence level: {confidence:.1%}")
    
    # Add relevant medical knowledge
    if relevant_knowledge:
        explanation.append(f"\n**Relevant Medical Insights:**")
        for item in relevant_knowledge:
            knowledge = item["knowledge"]
            explanation.append(f"• {knowledge['content']}")
    
    # Add personalized recommendations
    if relevant_knowledge:
        explanation.append(f"\n**Personalized Recommendations:**")
        all_recommendations = []
        for item in relevant_knowledge:
            all_recommendations.extend(item["knowledge"]["recommendations"])
        
        # Remove duplicates while preserving order
        unique_recommendations = list(dict.fromkeys(all_recommendations))
        for rec in unique_recommendations[:5]:  # Top 5 recommendations
            explanation.append(f"• {rec}")
    
    return "\n".join(explanation)

# Initialize models
models_dict = load_models()
embedding_model = load_embedding_model()
knowledge_embeddings = create_knowledge_embeddings(embedding_model)

if models_dict is not None:
    # Model selection
    st.subheader("Model Selection")
    selected_model_name = st.selectbox(
        "Choose a model for prediction:",
        options=list(models_dict.keys()),
        help="Select which machine learning model to use for prediction"
    )
    
    selected_model = models_dict[selected_model_name]
    st.info(f"Using **{selected_model_name}** model with RAG enhancement")
    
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
    
    if st.button("Analyze Heart Disease Risk with RAG", type="primary"):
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
            
            # Analyze risk factors for RAG
            risk_factors = analyze_risk_factors(input_data)
            
            # Retrieve relevant knowledge
            relevant_knowledge = retrieve_relevant_knowledge(
                risk_factors, embedding_model, knowledge_embeddings
            )
            
            # Generate RAG explanation
            rag_explanation = generate_rag_explanation(
                prediction, prediction_proba, relevant_knowledge, risk_factors
            )
            
            # Display results
            st.markdown("---")
            st.subheader("RAG-Enhanced Analysis")
            
            # Main prediction result
            if prediction == 1:
                st.error("High Risk of Heart Disease Detected")
            else:
                st.success("Low Risk of Heart Disease")
            
            # RAG explanation
            st.markdown("###Detailed Medical Analysis")
            st.markdown(rag_explanation)
            
            # Show probability scores
            if prediction_proba is not None:
                st.markdown("###Model Confidence")
                col3, col4 = st.columns(2)
                
                with col3:
                    st.metric(
                        "No Heart Disease", 
                        f"{prediction_proba[0]:.2%}",
                        help="Model confidence for no heart disease"
                    )
                
                with col4:
                    st.metric(
                        "Heart Disease Risk", 
                        f"{prediction_proba[1]:.2%}",
                        help="Model confidence for heart disease risk"
                    )
            
            # Risk factors identified
            if risk_factors:
                st.markdown("###Identified Risk Factors")
                risk_factor_names = {
                    "high_age_risk": "Advanced Age",
                    "chest_pain_ata": "Atypical Angina",
                    "chest_pain_ta": "Typical Angina", 
                    "high_cholesterol": "High Cholesterol",
                    "high_bp": "High Blood Pressure",
                    "exercise_angina": "Exercise-Induced Angina",
                    "abnormal_ecg": "Abnormal ECG",
                    "st_slope_flat_down": "Abnormal ST Slope",
                    "low_max_hr": "Low Maximum Heart Rate",
                    "high_oldpeak": "Significant ST Depression"
                }
                
                for factor in risk_factors:
                    if factor in risk_factor_names:
                        st.warning(f"{risk_factor_names[factor]}")
            
            # Technical details
            with st.expander("🔧 Technical Details"):
                st.write(f"**Model Used:** {selected_model_name}")
                st.write(f"**Risk Factors Identified:** {len(risk_factors)}")
                st.write(f"**Knowledge Base Matches:** {len(relevant_knowledge)}")
                if embedding_model:
                    st.write("**RAG Status:**Active")
                else:
                    st.write("**RAG Status:**Fallback mode (no embeddings)")
                
        except Exception as e:
            st.error(f"Error in RAG analysis: {str(e)}")
            st.write("Please check your inputs and model compatibility.")