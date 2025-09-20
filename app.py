# app.py
import streamlit as st
import pandas as pd
import joblib
import altair as alt
import google.generativeai as genai

# --- Page Configuration ---
st.set_page_config(
    page_title="NeuroDetect: EEG Seizure Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for a More Creative & Readable Dark Theme ---
st.markdown("""
<style>
    /* This CSS is designed to complement Streamlit's default dark theme */
    
    /* Title style - Larger with a subtle glow effect */
    .title-text {
        font-size: 4.5rem; /* Made the title even bigger */
        font-weight: 700;
        color: #FFFFFF; /* White text */
        text-align: center;
        padding: 25px 0;
        text-shadow: 0 0 10px rgba(0, 123, 255, 0.5), 0 0 20px rgba(0, 123, 255, 0.3);
    }

    /* Header style - Larger and with more spacing */
    .header-text {
        font-size: 2rem;
        font-weight: 600;
        color: #e1e1e1; /* Light gray text */
        padding-bottom: 10px;
        border-bottom: 2px solid #007bff;
        margin-bottom: 20px;
    }

    /* Custom button style */
    .stButton>button {
        background-color: #007bff; /* A vibrant blue */
        color: white;
        border-radius: 12px;
        padding: 12px 28px; /* Slightly larger button */
        border: none;
        font-size: 18px; /* Larger font */
        font-weight: bold;
        transition: all 0.3s;
        width: 100%; /* Make button fill the column */
    }
    .stButton>button:hover {
        background-color: #0056b3; /* A darker blue */
        box-shadow: 0 6px 12px 0 rgba(0,0,0,0.3);
        transform: translateY(-2px); /* Add a slight lift on hover */
    }

    /* Custom containers for results with larger text and shadow */
    .result-box {
        border-radius: 10px;
        padding: 25px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
        text-align: center;
        margin-bottom: 20px;
    }
    .success-box {
        background-color: #1c3d1c; /* Dark Green background */
        border-left: 10px solid #28a745; /* Bright Green border */
        color: #e8f5e9; /* Light Green text */
    }
    .error-box {
        background-color: #4d1818; /* Dark Red background */
        border-left: 10px solid #dc3545; /* Bright Red border */
        color: #ffebee; /* Light Red text */
    }
    .result-box h3 {
        font-size: 2.2rem; /* Larger result heading */
        margin-bottom: 15px;
    }
    .result-box p {
        font-size: 1.5rem !important; /* Larger confidence text */
    }
    
    /* Improve sidebar readability */
    .css-1d391kg p {
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


# --- API Key and Model Configuration ---
try:
    # Configure the Gemini API client with the key from secrets
    genai.configure(api_key=st.secrets["GOOGLE_API_KEY"])
    llm = genai.GenerativeModel('gemini-2.5-flash-preview-05-20')
except Exception:
    # This will prevent the app from crashing if the key is missing
    llm = None

# --- Functions ---
@st.cache_resource
def load_model():
    """Load the pre-trained model once and cache it."""
    try:
        model = joblib.load('eeg_seizure_model.joblib')
        return model
    except FileNotFoundError:
        return None

def get_gemini_insights(prediction_text, confidence):
    """Generates clinical insights using the Gemini API."""
    if llm is None:
        return "Could not generate insights. Please ensure your `GOOGLE_API_KEY` is set correctly in `.streamlit/secrets.toml`."

    prompt = f"""
    Act as a clinical neurophysiologist's assistant.
    A machine learning model analyzed a 1-second EEG data segment and produced the following result:

    - **Prediction**: {prediction_text}
    - **Model Confidence**: {confidence:.2f}%

    Based on this, provide a brief, clear clinical summary for a healthcare professional. The summary should include:
    1.  A concise interpretation of the model's finding.
    2.  Potential clinical implications of a "{prediction_text}" event.
    3.  A strong, clear disclaimer that this is an automated analysis for informational purposes and not a substitute for a diagnosis by a qualified neurologist who must review the full EEG context.

    Structure the response in Markdown with clear headings.
    """
    try:
        response = llm.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred while generating insights: {e}"


# --- Main Application ---
xgb_model = load_model()

if xgb_model is None:
    st.error("XGBoost model file not found! Make sure 'eeg_seizure_model.joblib' is in the correct folder.")
else:
    # --- Sidebar ---
    with st.sidebar:
        st.header("About NeuroDetect")
        st.write("""
        This application leverages a powerful XGBoost model to classify 1-second EEG segments. 
        It's designed to assist researchers and clinicians by providing rapid, automated analysis of potential seizure activity.
        """)
        st.markdown("---")
        st.header("Upload Your Data")
        uploaded_file = st.file_uploader("Upload an EEG data segment (CSV file)", type="csv", label_visibility="collapsed")
        st.markdown("---")
        st.info("The model was trained on the BEED dataset and achieved **99.88%** accuracy on the test set.")

    # --- Main Page ---
    st.markdown('<p class="title-text">NeuroDetect</p>', unsafe_allow_html=True)
    
    if uploaded_file is not None:
        try:
            # --- FINAL ROBUST FILE HANDLING ---
            uploaded_file.seek(0)
            first_line = uploaded_file.readline().decode()
            uploaded_file.seek(0)
            has_header = any(c.isalpha() for c in first_line)
            
            if has_header:
                df_uploaded = pd.read_csv(uploaded_file)
            else:
                df_uploaded = pd.read_csv(uploaded_file, header=None)
            
            df_for_viz = df_uploaded.copy()
            num_cols = df_for_viz.shape[1]
            viz_channel_names = [f'Channel {i+1}' for i in range(num_cols)]
            df_for_viz.columns = viz_channel_names

            # --- UI LAYOUT IMPROVEMENT ---
            st.markdown('<p class="header-text">EEG Signal Preview</p>', unsafe_allow_html=True)
            
            feature_channels = [col for col in df_for_viz.columns if 'Channel' in str(col)]
            selected_channels = st.multiselect("Select channels to visualize:", options=feature_channels, default=feature_channels[:3])
            
            if not selected_channels:
                st.warning("Please select at least one channel to visualize.")
            else:
                df_chart = df_for_viz[selected_channels].copy()
                if len(df_chart) > 1:
                    df_chart['Time'] = df_chart.index / 256.0
                else:
                    df_chart['Time'] = 0
                df_melted = df_chart.melt('Time', var_name='Channel', value_name='Voltage')
                base_chart = alt.Chart(df_melted).encode(x=alt.X('Time:Q', title='Time (seconds)'), y=alt.Y('Voltage:Q', title='Voltage (μV)'), color='Channel:N').interactive().properties(background='#0e1117').configure_axis(labelColor='white', titleColor='white').configure_legend(labelColor='white', titleColor='white')
                final_chart = base_chart.mark_point(size=100) if len(df_chart) == 1 else base_chart.mark_line()
                st.altair_chart(final_chart, use_container_width=True)

            st.markdown("---")
            
            if st.button("Analyze EEG Segment"):
                if df_uploaded.shape[1] >= 16:
                    prediction_data = df_uploaded.iloc[:, :16].apply(pd.to_numeric, errors='coerce').fillna(0)
                    model_feature_names = [f'X{i+1}' for i in range(16)]
                    prediction_data.columns = model_feature_names
                    
                    prediction = xgb_model.predict(prediction_data)
                    prediction_proba = xgb_model.predict_proba(prediction_data)
                    
                    first_prediction = prediction[0]
                    first_proba = prediction_proba[0]

                    if first_prediction == 1:
                        confidence = first_proba[1] * 100
                        prediction_text = "Seizure Detected"
                    else:
                        confidence = first_proba[0] * 100
                        prediction_text = "Non-Seizure"
                    
                    # --- Tabbed Results ---
                    tab1, tab2 = st.tabs(["Prediction Result", "AI Clinical Insights"])

                    with tab1:
                        if prediction_text == "Seizure Detected":
                            st.markdown(f'<div class="result-box error-box"><h3>{prediction_text}</h3><p>Confidence: <strong>{confidence:.2f}%</strong></p></div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="result-box success-box"><h3>{prediction_text}</h3><p>Confidence: <strong>{confidence:.2f}%</strong></p></div>', unsafe_allow_html=True)
                    
                    with tab2:
                        with st.spinner("Generating clinical summary..."):
                            insights = get_gemini_insights(prediction_text, confidence)
                            st.markdown(insights)
                else:
                    st.error(f"Error: The uploaded file has {df_uploaded.shape[1]} columns. The model requires 16 feature columns.")

        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")
    else:
        st.info("Please upload a CSV file using the sidebar to begin analysis.")
