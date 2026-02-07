# app.py 
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    :root {
        --primary: #3B82F6;
        --secondary: #8B5CF6;
        --accent: #10B981;
        --dark-bg: #0F172A;
        --card-dark: #1E293B;
        --text-light: #F1F5F9;
        --text-muted: #94A3B8;
    }

    .main-header {
        font-size: 3.5rem;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 50%, var(--accent) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        position: relative;
        padding-bottom: 1rem;
    }

    .main-header::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 50%;
        transform: translateX(-50%);
        width: 200px;
        height: 4px;
        background: linear-gradient(90deg, transparent, var(--primary), transparent);
        border-radius: 2px;
    }

    .sub-header {
        font-size: 2rem;
        color: var(--text-light);
        margin-top: 2.5rem;
        margin-bottom: 1.5rem;
        font-weight: 700;
        padding-left: 20px;
        position: relative;
    }

    .sub-header::before {
        content: '';
        position: absolute;
        left: 0;
        top: 50%;
        transform: translateY(-50%);
        width: 5px;
        height: 80%;
        background: linear-gradient(180deg, var(--primary), var(--secondary));
        border-radius: 10px;
    }

    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-radius: 20px;
        padding: 2rem;
        color: var(--text-light);
        margin: 1rem 0;
        box-shadow: 
            0 10px 30px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, var(--primary), var(--secondary));
    }

    .metric-card:hover {
        transform: translateY(-8px);
        border-color: rgba(59, 130, 246, 0.4);
        box-shadow: 
            0 20px 40px rgba(0, 0, 0, 0.4),
            inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }

    .prediction-card {
        background: linear-gradient(135deg, 
            rgba(168, 85, 247, 0.15), 
            rgba(236, 72, 153, 0.15));
        border: 1px solid rgba(168, 85, 247, 0.3);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        color: var(--text-light);
        margin: 2rem 0;
        box-shadow: 
            0 15px 35px rgba(168, 85, 247, 0.1),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
    }

    .prediction-card::after {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(
            circle at center,
            rgba(168, 85, 247, 0.1) 0%,
            transparent 70%
        );
        animation: pulse 4s ease-in-out infinite;
    }

    .feature-importance-card {
        background: linear-gradient(135deg, 
            rgba(59, 130, 246, 0.15), 
            rgba(16, 185, 129, 0.15));
        border: 1px solid rgba(59, 130, 246, 0.3);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem 0;
        color: var(--text-light);
        box-shadow: 
            0 15px 35px rgba(59, 130, 246, 0.1),
            inset 0 1px 0 rgba(255, 255, 255, 0.1);
    }

    .insight-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 1.8rem;
        margin: 1.2rem 0;
        color: var(--text-light);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
        transition: transform 0.3s ease;
    }

    .insight-card:hover {
        transform: translateX(10px);
        background: rgba(255, 255, 255, 0.08);
    }

    .stButton button {
        background: linear-gradient(135deg, var(--primary), var(--secondary));
        color: white;
        font-weight: 600;
        padding: 0.9rem 2.5rem;
        border-radius: 12px;
        border: none;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        letter-spacing: 0.5px;
        box-shadow: 0 5px 15px rgba(59, 130, 246, 0.3);
    }

    .stButton button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
        transition: left 0.5s ease;
    }

    .stButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.5);
    }

    .stButton button:hover::before {
        left: 100%;
    }

    .success-box {
        background: linear-gradient(135deg, 
            rgba(16, 185, 129, 0.2), 
            rgba(34, 197, 94, 0.2));
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-left: 6px solid var(--accent);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 1.8rem;
        color: var(--text-light);
        margin: 1.5rem 0;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.15);
    }

    .warning-box {
        background: linear-gradient(135deg, 
            rgba(245, 158, 11, 0.2), 
            rgba(251, 191, 36, 0.2));
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-left: 6px solid #F59E0B;
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 1.8rem;
        color: var(--text-light);
        margin: 1.5rem 0;
        box-shadow: 0 10px 25px rgba(245, 158, 11, 0.15);
    }

    .danger-box {
        background: linear-gradient(135deg, 
            rgba(239, 68, 68, 0.2), 
            rgba(220, 38, 38, 0.2));
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-left: 6px solid #EF4444;
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 1.8rem;
        color: var(--text-light);
        margin: 1.5rem 0;
        box-shadow: 0 10px 25px rgba(239, 68, 68, 0.15);
    }

    @keyframes pulse {
        0%, 100% { opacity: 0.5; }
        50% { opacity: 0.8; }
    }

    /* Smooth fade-in animation */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    .metric-card, .prediction-card, .feature-importance-card {
        animation: fadeInUp 0.6s ease-out;
    }

    /* Custom scrollbar for dark theme */
    ::-webkit-scrollbar {
        width: 10px;
    }

    ::-webkit-scrollbar-track {
        background: var(--dark-bg);
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, var(--primary), var(--secondary));
        border-radius: 5px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, var(--secondary), var(--primary));
    }
</style>
""", unsafe_allow_html=True)

# Load model and encoders
@st.cache_resource
def load_model():
    try:
        with open('models/churn_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/label_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        with open('models/numerical_info.pkl', 'rb') as f:
            numerical_info = pickle.load(f)
        
        # Load test predictions if available
        try:
            test_predictions = pd.read_csv('models/test_predictions.csv')
        except:
            test_predictions = None
            
        return model, encoders, feature_names, numerical_info, test_predictions
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, None, None

# Load data for analysis
@st.cache_data
def load_data():
    customer = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customer["Churn"] = customer["Churn"].map({"Yes": 1, "No": 0})
    return customer

def create_input_features():
    """Create a dictionary of input features with proper encoding"""
    features = {}
    
    # Personal Information
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        features['gender'] = st.selectbox("Gender", ["Male", "Female"])
    with col2:
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        features['SeniorCitizen'] = 1 if senior_citizen == "Yes" else 0
    with col3:
        features['Partner'] = st.selectbox("Partner", ["No", "Yes"])
    with col4:
        features['Dependents'] = st.selectbox("Dependents", ["No", "Yes"])
    
    # Account Information
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        features['tenure'] = st.slider("Tenure (months)", 0, 72, 12)
    with col2:
        features['MonthlyCharges'] = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.01)
    with col3:
        features['TotalCharges'] = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0, step=0.01)
    
    # Services
    st.markdown("---")
    st.subheader("📞 Services")
    col1, col2, col3 = st.columns(3)
    with col1:
        features['PhoneService'] = st.selectbox("Phone Service", ["No", "Yes"])
        features['MultipleLines'] = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    with col2:
        features['InternetService'] = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        features['OnlineSecurity'] = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    with col3:
        features['OnlineBackup'] = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        features['DeviceProtection'] = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    
    col1, col2, col3 = st.columns(3)
    with col1:
        features['TechSupport'] = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    with col2:
        features['StreamingTV'] = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    with col3:
        features['StreamingMovies'] = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    
    # Contract and Payment
    st.markdown("---")
    st.subheader("📝 Contract & Payment")
    col1, col2 = st.columns(2)
    with col1:
        features['Contract'] = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    with col2:
        features['PaymentMethod'] = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
    
    features['PaperlessBilling'] = st.selectbox("Paperless Billing", ["No", "Yes"])
    
    return features

def show_prediction(model, encoders, feature_names, customer):
    st.markdown('<h1 class="main-header">🤝 Predict Customer Churn</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("### 📝 Enter Customer Details")
        features = create_input_features()
        
        if st.button("🚀 Predict Churn Risk", type="primary"):
            if model and encoders:
                try:
                    # Prepare input data
                    input_dict = {}
                    
                    # Debug: Print what we're trying to encode
                    st.write("Debug - Features to encode:", features)
                    
                    # Encode categorical features
                    for feature, value in features.items():
                        if feature in encoders:
                            try:
                                # Convert value to string for encoding
                                encoded_value = encoders[feature].transform([str(value)])[0]
                                input_dict[feature] = encoded_value
                                st.write(f"Encoded {feature}: '{value}' -> {encoded_value}")
                            except Exception as e:
                                st.warning(f"Warning: Could not encode {feature}='{value}': {e}")
                                # Try alternative encoding
                                if value == "No":
                                    input_dict[feature] = 0
                                elif value == "Yes":
                                    input_dict[feature] = 1
                                elif value in ["No internet service", "No phone service"]:
                                    input_dict[feature] = 2
                                else:
                                    input_dict[feature] = 0
                        else:
                            # For numerical features (including SeniorCitizen)
                            if isinstance(value, (int, float)):
                                input_dict[feature] = float(value)
                            else:
                                # Try to convert string to float
                                try:
                                    input_dict[feature] = float(value)
                                except:
                                    input_dict[feature] = 0
                    
                    # Create DataFrame
                    input_df = pd.DataFrame([input_dict])
                    
                    # Ensure all required features are present
                    missing_features = [f for f in feature_names if f not in input_df.columns]
                    if missing_features:
                        st.write(f"Adding missing features: {missing_features}")
                        for f in missing_features:
                            input_df[f] = 0
                    
                    # Reorder columns to match training
                    input_df = input_df[feature_names]
                    
                    # Debug: Show final input
                    st.write("Final input data:")
                    st.dataframe(input_df)
                    
                    # Make prediction
                    prediction = model.predict(input_df)[0]
                    probability = model.predict_proba(input_df)[0][1]
                    
                    # Store in session state
                    st.session_state.prediction_result = {
                        'prediction': prediction,
                        'probability': probability,
                        'features': features
                    }
                    st.session_state.prediction_made = True
                    
                    # Rerun to show results
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    import traceback
                    st.write(traceback.format_exc())
            else:
                st.error("Model not loaded properly. Please check if model files exist.")
    
    # Show results if prediction was made
    if st.session_state.get('prediction_made', False):
        with col2:
            result = st.session_state.prediction_result
            prediction = result['prediction']
            probability = result['probability']
            
            st.markdown("### 📊 Prediction Results")
            
            # Probability Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Churn Risk Score", 'font': {'size': 24}},
                delta={'reference': 50, 'increasing': {'color': "red"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': 'green'},
                        {'range': [30, 70], 'color': 'yellow'},
                        {'range': [70, 100], 'color': 'red'}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': probability * 100
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Result Card
            if prediction == 1:
                st.markdown('<div class="danger-box">', unsafe_allow_html=True)
                st.markdown("## ⚠️ HIGH CHURN RISK")
                st.markdown(f"**Probability: {probability:.1%}**")
                st.markdown("### 🛡️ Recommended Actions:")
                st.markdown("""
                - **Immediate retention call**
                - **Offer loyalty discount (15-20%)**
                - **Upgrade contract to annual**
                - **Assign dedicated account manager**
                - **Personalized offer based on usage**
                """)
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.markdown("## ✅ LOW CHURN RISK")
                st.markdown(f"**Probability: {probability:.1%}**")
                st.markdown("### 💡 Retention Opportunities:")
                st.markdown("""
                - **Maintain regular engagement**
                - **Consider upsell opportunities**
                - **Request referrals**
                - **Renewal reminder 60 days before**
                - **Collect feedback for improvement**
                """)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Feature Impact Analysis
            st.markdown("### 🔍 Key Factors Influencing This Prediction:")
            
            if hasattr(model, 'feature_importances_'):
                # Get feature importances
                importances = model.feature_importances_
                feature_imp = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                # Show top 5 features
                top_features = feature_imp.head(5)
                for _, row in top_features.iterrows():
                    feature = row['Feature']
                    importance = row['Importance']
                    feature_value = result['features'].get(feature, 'N/A')
                    
                    # Simple impact indicator
                    if feature in ['MonthlyCharges', 'TotalCharges']:
                        impact = "↑ Increases risk"
                    elif feature in ['tenure', 'Contract']:
                        impact = "↓ Reduces risk"
                    else:
                        impact = "→ Neutral impact"
                    
                    st.write(f"• **{feature}** ({feature_value}) - {impact}")
            
            # Reset button
            if st.button("🔄 Make Another Prediction"):
                st.session_state.prediction_made = False
                st.rerun()
    
    else:
        # Show instructions if no prediction yet
        with col2:
            st.markdown("### ℹ️ How it works")
            st.markdown("""
            <div class="insight-card">
            <p>1. Fill in customer details on the left</p>
            <p>2. Click <b>'Predict Churn Risk'</b></p>
            <p>3. View prediction results here</p>
            <p>4. See recommended actions</p>
            <p>5. Understand key influencing factors</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 📋 Prediction Scale")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown("""
                <div style="background: green; color: white; padding: 10px; border-radius: 5px; text-align: center;">
                <b>0-30%</b><br>Low Risk
                </div>
                """, unsafe_allow_html=True)
            with col_b:
                st.markdown("""
                <div style="background: orange; color: white; padding: 10px; border-radius: 5px; text-align: center;">
                <b>30-70%</b><br>Medium Risk
                </div>
                """, unsafe_allow_html=True)
            with col_c:
                st.markdown("""
                <div style="background: red; color: white; padding: 10px; border-radius: 5px; text-align: center;">
                <b>70-100%</b><br>High Risk
                </div>
                """, unsafe_allow_html=True)

def show_overview(customer, model_metrics=None):
    st.markdown('<h1 class="main-header">🤝 Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        total_customers = len(customer)
        st.metric("Total Customers", f"{total_customers:,}")
        st.markdown('<p style="font-size: 0.9rem; opacity: 0.9;">Dataset Size</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        churn_rate = customer['Churn'].mean() * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
        st.markdown('<p style="font-size: 0.9rem; opacity: 0.9;">Percentage of churned customers</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_tenure = customer['tenure'].mean()
        st.metric("Avg Tenure", f"{avg_tenure:.1f} months")
        st.markdown('<p style="font-size: 0.9rem; opacity: 0.9;">Average customer loyalty</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        avg_monthly = customer['MonthlyCharges'].mean()
        st.metric("Avg Monthly", f"${avg_monthly:.2f}")
        st.markdown('<p style="font-size: 0.9rem; opacity: 0.9;">Average monthly charges</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Churn Distribution
    st.markdown('<h2 class="sub-header">📈 Churn Distribution</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Interactive pie chart
        fig = px.pie(
            customer, 
            names=customer['Churn'].map({0: 'No Churn', 1: 'Churn'}),
            hole=0.4,
            color=customer['Churn'].map({0: 'No Churn', 1: 'Churn'}),
            color_discrete_map={'No Churn': '#2E86AB', 'Churn': '#A23B72'},
            title="Customer Churn Distribution"
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<div class="insight-card">', unsafe_allow_html=True)
        st.subheader("🔍 Quick Insights")
        
        # Calculate some insights
        churn_by_contract = customer.groupby('Contract')['Churn'].mean().sort_values(ascending=False)
        top_contract = churn_by_contract.index[0]
        top_contract_rate = churn_by_contract.iloc[0] * 100
        
        st.write(f"• **{churn_rate:.1f}%** of customers churn")
        st.write(f"• Highest churn in **{top_contract}** contracts")
        st.write(f"• **{top_contract_rate:.1f}%** churn rate for {top_contract}")
        
        # High risk indicators
        st.write("**High Risk Indicators:**")
        st.write("• Month-to-month contracts")
        st.write("• Electronic check payments")
        st.write("• No tech support")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Model Performance Summary
    if model_metrics:
        st.markdown('<h2 class="sub-header">🎯 Model Performance</h2>', unsafe_allow_html=True)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        metrics = [
            ("Accuracy", f"{model_metrics.get('accuracy', 0.78)*100:.1f}%", "#4CAF50"),
            ("AUC Score", f"{model_metrics.get('roc_auc', 0.82)*100:.1f}%", "#2196F3"),
            ("Precision", f"{model_metrics.get('precision', 0.59)*100:.1f}%", "#FF9800"),
            ("Recall", f"{model_metrics.get('recall', 0.57)*100:.1f}%", "#9C27B0"),
            ("F1-Score", f"{model_metrics.get('f1_score', 0.58)*100:.1f}%", "#F44336")
        ]
        
        for idx, (name, value, color) in enumerate(metrics):
            with [col1, col2, col3, col4, col5][idx]:
                st.markdown(f"""
                <div style="background: {color}; border-radius: 10px; padding: 1.2rem; color: white; text-align: center;">
                    <h4 style="margin: 0; font-size: 1rem;">{name}</h4>
                    <h2 style="margin: 0.5rem 0; font-size: 1.8rem;">{value}</h2>
                </div>
                """, unsafe_allow_html=True)
    
    # Quick Statistics
    st.markdown('<h2 class="sub-header">📊 Customer Statistics</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.histogram(
            customer, 
            x='tenure', 
            nbins=30,
            title='Tenure Distribution',
            color_discrete_sequence=['#3B82F6']
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(
            customer, 
            x='Churn', 
            y='MonthlyCharges',
            color='Churn',
            color_discrete_map={0: '#2E86AB', 1: '#A23B72'},
            title='Monthly Charges by Churn Status'
        )
        fig.update_layout(height=350, xaxis_title="", showlegend=False)
        fig.update_xaxes(ticktext=['No Churn', 'Churn'], tickvals=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

def show_model_analysis(model, customer, test_predictions=None):
    st.markdown('<h1 class="main-header">🤖 Model Analysis & Performance</h1>', unsafe_allow_html=True)
    
    # Feature Importance
    st.markdown('<h2 class="sub-header">📊 Feature Importance Analysis</h2>', unsafe_allow_html=True)
    
    if hasattr(model, 'feature_importances_'):
        # Get feature importance
        feature_names = customer.drop(['Churn', 'customerID'], axis=1, errors='ignore').columns
        importances = model.feature_importances_
        
        # Create feature importance dataframe
        feature_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        col1, col2 = st.columns([3, 2])
        
        with col1:
            # Bar chart
            fig = px.bar(
                feature_imp.head(15),
                x='Importance',
                y='Feature',
                orientation='h',
                title='Top 15 Most Important Features',
                color='Importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown('<div class="feature-importance-card">', unsafe_allow_html=True)
            st.subheader("🔑 Key Insights")
            
            st.write("**Top 5 Features:**")
            for i, (_, row) in enumerate(feature_imp.head(5).iterrows(), 1):
                st.write(f"{i}. **{row['Feature']}** ({row['Importance']:.3f})")
            
            st.write("\n**Business Impact:**")
            st.write("• Monthly charges significantly affect churn")
            st.write("• Contract type is crucial for retention")
            st.write("• Tenure indicates customer loyalty")
            st.write("• Support services reduce churn risk")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Download feature importance
            csv = feature_imp.to_csv(index=False)
            st.download_button(
                label="📥 Download Feature Importance",
                data=csv,
                file_name="feature_importance.csv",
                mime="text/csv"
            )
    
    # Model Performance Metrics
    st.markdown('<h2 class="sub-header">📈 Performance Metrics</h2>', unsafe_allow_html=True)
    
    if test_predictions is not None:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Confusion Matrix
            cm = confusion_matrix(test_predictions['actual'], test_predictions['predicted'])
            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale='Blues',
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['No Churn', 'Churn'],
                y=['No Churn', 'Churn'],
                title="Confusion Matrix"
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # ROC Curve
            fpr, tpr, _ = roc_curve(test_predictions['actual'], test_predictions['probability'])
            roc_auc = auc(fpr, tpr)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                line=dict(color='#FF6B6B', width=3),
                name=f'ROC curve (AUC = {roc_auc:.3f})'
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                line=dict(color='gray', width=2, dash='dash'),
                name='Random classifier'
            ))
            
            fig.update_layout(
                title=f'ROC Curve (AUC = {roc_auc:.3f})',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=350,
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col3:
            # Metrics Summary
            accuracy = accuracy_score(test_predictions['actual'], test_predictions['predicted'])
            report = classification_report(test_predictions['actual'], test_predictions['predicted'], output_dict=True)
            
            metrics_data = {
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC Score'],
                'Value': [
                    f"{accuracy:.2%}",
                    f"{report['1']['precision']:.2%}",
                    f"{report['1']['recall']:.2%}",
                    f"{report['1']['f1-score']:.2%}",
                    f"{roc_auc:.2%}"
                ]
            }
            
            df_metrics = pd.DataFrame(metrics_data)
            fig = px.bar(
                df_metrics,
                x='Value',
                y='Metric',
                orientation='h',
                color='Value',
                color_continuous_scale='RdYlGn',
                title="Model Performance Metrics"
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    # Model Comparison
    st.markdown('<h2 class="sub-header">⚖️ Model Comparison</h2>', unsafe_allow_html=True)
    
    models_comparison = pd.DataFrame({
        'Model': ['Decision Tree', 'Random Forest', 'XGBoost'],
        'Accuracy': [0.74, 0.78, 0.76],
        'Precision': [0.52, 0.59, 0.56],
        'Recall': [0.50, 0.57, 0.54],
        'AUC Score': [0.72, 0.82, 0.79]
    })
    
    fig = go.Figure()
    metrics = ['Accuracy', 'Precision', 'Recall', 'AUC Score']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    for metric, color in zip(metrics, colors):
        fig.add_trace(go.Bar(
            name=metric,
            x=models_comparison['Model'],
            y=models_comparison[metric],
            marker_color=color
        ))
    
    fig.update_layout(
        title="Model Performance Comparison",
        barmode='group',
        height=400,
        yaxis_title="Score",
        yaxis_range=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

def show_data_insights(customer):
    st.markdown('<h1 class="main-header">🤖 Customer Data Insights</h1>', unsafe_allow_html=True)
    
    # Create a cleaned copy of the data for analysis
    customer_clean = customer.copy()
    
    # Handle TotalCharges column - it might have empty strings or spaces
    if 'TotalCharges' in customer_clean.columns:
        # Convert to string first to handle any type
        customer_clean['TotalCharges'] = customer_clean['TotalCharges'].astype(str)
        # Replace empty strings and spaces with '0'
        customer_clean['TotalCharges'] = customer_clean['TotalCharges'].str.strip()
        customer_clean['TotalCharges'] = customer_clean['TotalCharges'].replace(['', ' ', '  ', '   '], '0')
        # Convert to numeric
        customer_clean['TotalCharges'] = pd.to_numeric(customer_clean['TotalCharges'], errors='coerce')
        # Fill any remaining NaN values
        customer_clean['TotalCharges'].fillna(0, inplace=True)
    
    # Ensure other numeric columns are numeric
    numeric_columns = ['tenure', 'MonthlyCharges', 'SeniorCitizen', 'Churn']
    for col in numeric_columns:
        if col in customer_clean.columns:
            # Convert to string first, then clean
            customer_clean[col] = customer_clean[col].astype(str)
            customer_clean[col] = customer_clean[col].str.strip()
            customer_clean[col] = customer_clean[col].replace(['', ' ', '  ', '   '], '0')
            customer_clean[col] = pd.to_numeric(customer_clean[col], errors='coerce')
            customer_clean[col].fillna(0, inplace=True)
    
    # Interactive Filters
    st.markdown('<h2 class="sub-header">🔍 Interactive Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        # Add unique key to each selectbox to avoid StreamlitDuplicateElementId error
        selected_contract = st.selectbox(
            "Filter by Contract", 
            ["All", "Month-to-month", "One year", "Two year"],
            key="contract_filter"
        )
    with col2:
        selected_internet = st.selectbox(
            "Filter by Internet Service", 
            ["All", "DSL", "Fiber optic", "No"],
            key="internet_filter"
        )
    with col3:
        selected_payment = st.selectbox(
            "Filter by Payment Method", 
            ["All", "Electronic check", "Mailed check", 
             "Bank transfer (automatic)", "Credit card (automatic)"],
            key="payment_filter"
        )
    
    # Apply filters
    filtered_data = customer_clean.copy()
    if selected_contract != "All":
        filtered_data = filtered_data[filtered_data['Contract'] == selected_contract]
    if selected_internet != "All":
        filtered_data = filtered_data[filtered_data['InternetService'] == selected_internet]
    if selected_payment != "All":
        filtered_data = filtered_data[filtered_data['PaymentMethod'] == selected_payment]
    
    # Show filtered data info in a subtle way
    with st.expander(f"📊 Data Summary ({len(filtered_data)} customers)"):
        st.write(f"**Total customers in view:** {len(filtered_data)}")
        if len(filtered_data) > 0:
            st.write(f"**Churn rate in view:** {filtered_data['Churn'].mean()*100:.1f}%")
    
    # Correlation Heatmap
    st.markdown('<h2 class="sub-header">🔗 Feature Correlations</h2>', unsafe_allow_html=True)
    
    # Select only numerical columns that should exist
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn']
    
    # Check which columns actually exist in the data
    available_numerical_cols = [col for col in numerical_cols if col in filtered_data.columns]
    
    if len(available_numerical_cols) >= 2:
        try:
            # Create a dataframe with only numeric columns
            numeric_data = filtered_data[available_numerical_cols].copy()
            
            # Force all columns to be numeric
            for col in available_numerical_cols:
                if not pd.api.types.is_numeric_dtype(numeric_data[col]):
                    numeric_data[col] = pd.to_numeric(numeric_data[col], errors='coerce')
                    numeric_data[col].fillna(0, inplace=True)
            
            # Calculate correlation
            corr_data = numeric_data.corr()
            
            fig = px.imshow(
                corr_data,
                text_auto='.2f',
                color_continuous_scale='RdBu',
                title=f"Correlation Matrix (Filtered: {len(filtered_data)} customers)",
                aspect="auto"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error creating correlation matrix: {str(e)}")
    else:
        st.warning(f"Not enough numeric columns available for correlation analysis.")
    
    # Distribution Analysis
    st.markdown('<h2 class="sub-header">📊 Distribution Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn by Contract Type
        try:
            # Ensure Churn is numeric
            if 'Churn' in filtered_data.columns and 'Contract' in filtered_data.columns:
                # Clean the data
                chart_data = filtered_data[['Contract', 'Churn']].copy()
                chart_data['Churn'] = pd.to_numeric(chart_data['Churn'], errors='coerce')
                chart_data = chart_data.dropna()
                
                contract_churn = chart_data.groupby('Contract')['Churn'].mean().reset_index()
                contract_churn['Churn Rate'] = contract_churn['Churn'] * 100
                
                fig = px.bar(
                    contract_churn,
                    x='Contract',
                    y='Churn Rate',
                    title='Churn Rate by Contract Type',
                    color='Churn Rate',
                    color_continuous_scale='Viridis',
                    text='Churn Rate'
                )
                fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating contract churn chart: {str(e)}")
    
    with col2:
        # Churn by Internet Service
        try:
            if 'InternetService' in filtered_data.columns and 'Churn' in filtered_data.columns:
                # Clean the data
                chart_data = filtered_data[['InternetService', 'Churn']].copy()
                chart_data['Churn'] = pd.to_numeric(chart_data['Churn'], errors='coerce')
                chart_data = chart_data.dropna()
                
                internet_churn = chart_data.groupby('InternetService')['Churn'].mean().reset_index()
                internet_churn['Churn Rate'] = internet_churn['Churn'] * 100
                
                fig = px.pie(
                    internet_churn,
                    names='InternetService',
                    values='Churn Rate',
                    title='Churn Distribution by Internet Service',
                    hole=0.4,
                    color='InternetService',
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating internet service chart: {str(e)}")
    
    # Advanced Insights
    st.markdown('<h2 class="sub-header">💡 Advanced Insights</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Tenure vs Monthly Charges
        try:
            # Ensure we have the required columns and they're numeric
            required_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
            available_cols = [col for col in required_cols if col in filtered_data.columns]
            
            if len(available_cols) >= 4:
                # Create a clean dataset for the scatter plot
                scatter_data = filtered_data[available_cols].copy()
                
                # Convert all to numeric
                for col in available_cols:
                    scatter_data[col] = pd.to_numeric(scatter_data[col], errors='coerce')
                
                # Drop rows with NaN values
                scatter_data = scatter_data.dropna()
                
                # Sample if too many points
                if len(scatter_data) > 1000:
                    scatter_data = scatter_data.sample(1000, random_state=42)
                
                # Convert Churn to string for discrete coloring
                scatter_data['Churn'] = scatter_data['Churn'].astype(str)
                
                fig = px.scatter(
                    scatter_data,
                    x='tenure',
                    y='MonthlyCharges',
                    color='Churn',
                    size='TotalCharges',
                    title='Tenure vs Monthly Charges (Colored by Churn)',
                    color_discrete_map={'0': '#2E86AB', '1': '#A23B72'},
                    opacity=0.7,
                    hover_data=['tenure', 'MonthlyCharges', 'TotalCharges']
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning(f"Missing columns for scatter plot.")
        except Exception as e:
            st.error(f"Error creating scatter plot: {str(e)}")
    
    with col2:
        # Services Impact Analysis (simplified version)
        try:
            services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
            available_services = [s for s in services if s in filtered_data.columns]
            
            if available_services and 'Churn' in filtered_data.columns:
                service_data = []
                
                for service in available_services:
                    # Create a clean dataframe for this service
                    temp_data = filtered_data[[service, 'Churn']].copy()
                    
                    # Convert to numeric
                    temp_data['Churn'] = pd.to_numeric(temp_data['Churn'], errors='coerce')
                    temp_data[service] = pd.to_numeric(temp_data[service], errors='coerce')
                    temp_data = temp_data.dropna()
                    
                    if len(temp_data) > 0:
                        # Get unique values (simplified approach)
                        unique_vals = temp_data[service].unique()
                        if len(unique_vals) >= 2:
                            # Sort values and get churn rates
                            churn_rates = temp_data.groupby(service)['Churn'].mean()
                            
                            if len(churn_rates) >= 2:
                                # Find min and max churn rates
                                min_churn = churn_rates.min()
                                max_churn = churn_rates.max()
                                
                                if max_churn > 0:
                                    reduction = ((max_churn - min_churn) / max_churn) * 100
                                    service_data.append({
                                        'Service': service,
                                        'Churn Reduction': reduction
                                    })
                
                if service_data:
                    service_df = pd.DataFrame(service_data)
                    fig = px.bar(
                        service_df.sort_values('Churn Reduction', ascending=True),
                        x='Churn Reduction',
                        y='Service',
                        orientation='h',
                        title='Churn Reduction with Services',
                        color='Churn Reduction',
                        color_continuous_scale='Greens',
                        text='Churn Reduction'
                    )
                    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Could not calculate churn reduction for services. The data may be encoded differently.")
            else:
                st.info("Service columns or Churn column not available for analysis.")
        except Exception as e:
            st.error(f"Error creating services impact chart: {str(e)}")
    
    # Download filtered data
    try:
        csv = filtered_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data",
            data=csv,
            file_name="filtered_customer_data.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_filtered_data"
        )
    except Exception as e:
        st.error(f"Error preparing data for download: {str(e)}")

def main():
    # Initialize session state
    if 'prediction_made' not in st.session_state:
        st.session_state.prediction_made = False
    
    # Load data and model
    customer = load_data()
    model, encoders, feature_names, numerical_info, test_predictions = load_model()
    
    if model is None:
        st.error("⚠️ Model not loaded. Please ensure you have run the training pipeline first.")
        st.info("Run: `python model_pipeline.py` to train and save the model.")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 20px 0;">
            <h2 style="color: #1E3A8A;">📊 Churn Predictor</h2>
            <p style="color: #666; font-size: 0.9rem;">AI-powered customer retention</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.image("https://cdn-icons-png.flaticon.com/512/2103/2103655.png", width=100)
        
        st.markdown("---")
        st.markdown("### 🧭 Navigation")
        page = st.radio(
            "Select a page",
            ["🏠 Dashboard Overview", "🔮 Predict Churn", "🤖 Model Analysis", "📊 Data Insights"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Model Info
        st.markdown("### ℹ️ Model Information")
        if numerical_info and 'model_metrics' in numerical_info:
            metrics = numerical_info['model_metrics']
            st.metric("Accuracy", f"{metrics.get('accuracy', 0.78)*100:.1f}%")
            st.metric("AUC Score", f"{metrics.get('roc_auc', 0.82)*100:.1f}%")
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        st.write(f"• **Total Customers:** {len(customer):,}")
        st.write(f"• **Churn Rate:** {customer['Churn'].mean()*100:.1f}%")
        st.write(f"• **Avg Monthly:** ${customer['MonthlyCharges'].mean():.2f}")
        
        st.markdown("---")
        st.markdown("#### 💡 Tips")
        st.info("""
        - **High monthly charges** increase churn risk
        - **Long-term contracts** reduce churn
        - **Tech support** improves retention
        - **Electronic checks** have highest churn
        """)
    
    # Page routing
    if page == "🏠 Dashboard Overview":
        model_metrics = numerical_info.get('model_metrics', {}) if numerical_info else {}
        show_overview(customer, model_metrics)
    elif page == "🔮 Predict Churn":
        show_prediction(model, encoders, feature_names, customer)
    elif page == "🤖 Model Analysis":
        show_model_analysis(model, customer, test_predictions)
    elif page == "📊 Data Insights":
        show_data_insights(customer)

if __name__ == "__main__":
    main()