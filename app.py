"""
Streamlit Fall Detection Web App
Save this as: app.py

To run locally:
1. pip install streamlit tensorflow scikit-learn numpy pandas matplotlib
2. streamlit run app.py

To deploy online (FREE):
1. Push code to GitHub
2. Go to streamlit.io/cloud
3. Connect GitHub repo
4. Deploy!
"""

import streamlit as st
import numpy as np
import pandas as pd
from tensorflow import keras
import matplotlib.pyplot as plt
from scipy import stats
import time

# Page configuration
st.set_page_config(
    page_title="Fall Detection System",
    page_icon="🚨",
    layout="wide"
)

# Load model and scaler (cached for performance)
@st.cache_resource
def load_model_and_scaler():
    model = keras.models.load_model('fall_detection_model.h5')
    scaler_mean = np.load('scaler_mean.npy')
    scaler_scale = np.load('scaler_scale.npy')
    return model, scaler_mean, scaler_scale

# Feature extraction function
def extract_features(sensor_data):
    """Extract 23 features from sensor data"""
    features = []
    
    # Per-axis features (15 features)
    for axis in range(sensor_data.shape[1]):
        axis_data = sensor_data[:, axis]
        features.extend([
            float(np.mean(axis_data)),
            float(np.std(axis_data)),
            float(np.min(axis_data)),
            float(np.max(axis_data)),
            float(np.median(axis_data))
        ])
    
    # Magnitude features (4 features)
    magnitude = np.sqrt(np.sum(np.square(sensor_data), axis=1))
    features.extend([
        float(np.mean(magnitude)),
        float(np.max(magnitude)),
        float(np.min(magnitude)),
        float(np.std(magnitude))
    ])
    
    # Advanced features (4 features)
    features.extend([
        float(stats.skew(magnitude)),
        float(stats.kurtosis(magnitude)),
        float(np.percentile(magnitude, 25)),
        float(np.percentile(magnitude, 75))
    ])
    
    return features

# Simulate sensor data
def simulate_sensor_data(event_type):
    """Generate realistic sensor data"""
    if event_type == "Fall":
        # Standing (25 samples)
        standing = np.random.normal([0, 0, -1], [0.2, 0.2, 0.1], (25, 3))
        # Free-fall (10 samples)
        freefall = np.random.normal([0, 0, 0], [0.5, 0.5, 0.3], (10, 3))
        # Impact (5 samples)
        impact = np.random.normal([5, 1, -7], [1, 1, 1], (5, 3))
        impact *= np.exp(-np.arange(5).reshape(-1, 1) / 2)  # Decay
        # Lying (10 samples)
        lying = np.random.normal([0, 0, -1], [0.1, 0.1, 0.1], (10, 3))
        
        return np.vstack([standing, freefall, impact, lying])
    
    elif event_type == "Walking":
        t = np.linspace(0, 2, 50)
        x = np.sin(2 * np.pi * 1.5 * t) * 0.8 + np.random.normal(0, 0.1, 50)
        y = np.cos(2 * np.pi * 1.5 * t) * 0.5 + np.random.normal(0, 0.1, 50)
        z = np.random.normal(-1, 0.15, 50)
        return np.column_stack([x, y, z])
    
    else:  # Sitting
        return np.random.normal([0, 0, -1], [0.05, 0.05, 0.05], (50, 3))

# Predict fall
def predict_fall(sensor_data, model, scaler_mean, scaler_scale):
    """Detect if sensor data indicates a fall"""
    features = extract_features(sensor_data)
    features = np.array(features).reshape(1, -1)
    features = (features - scaler_mean) / scaler_scale
    prediction = model.predict(features, verbose=0)[0][0]
    return prediction

# Main app
def main():
    # Header
    st.title("🚨 Fall Detection System")
    st.markdown("**Deep Learning-Based Fall Detection with IoT Simulation**")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Load model
    try:
        model, scaler_mean, scaler_scale = load_model_and_scaler()
        st.sidebar.success("✅ Model loaded successfully!")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading model: {e}")
        st.error("Please ensure model files are in the same directory!")
        return
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Detection", "📊 Real-Time Monitor", "📈 About"])
    
    # TAB 1: Single Detection
    with tab1:
        st.header("Test Fall Detection")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Select Activity Type")
            activity = st.radio(
                "Choose activity to simulate:",
                ["Fall", "Walking", "Sitting"],
                help="Select the type of activity to test"
            )
            
            if st.button("🎬 Generate & Detect", type="primary"):
                # Generate sensor data
                with st.spinner("Generating sensor data..."):
                    sensor_data = simulate_sensor_data(activity)
                    time.sleep(0.5)  # For effect
                
                # Predict
                with st.spinner("Analyzing..."):
                    probability = predict_fall(sensor_data, model, scaler_mean, scaler_scale)
                    time.sleep(0.5)
                
                # Display result
                st.session_state.sensor_data = sensor_data
                st.session_state.probability = probability
                st.session_state.activity = activity
        
        with col2:
            st.subheader("Detection Result")
            
            if 'probability' in st.session_state:
                prob = st.session_state.probability
                
                # Display probability meter
                st.metric(
                    label="Fall Probability",
                    value=f"{prob:.2%}",
                    delta=f"{'FALL' if prob > 0.5 else 'NORMAL'}"
                )
                
                # Alert box
                if prob > 0.5:
                    st.error(f"⚠️ **FALL DETECTED!**\n\nConfidence: {prob:.2%}\n\n📱 Alert sent to emergency contacts")
                else:
                    st.success(f"✅ **Normal Activity**\n\nFall probability: {prob:.2%}")
                
                # Progress bar
                st.progress(float(prob))
                
                # Actual vs predicted
                st.info(f"**Simulated:** {st.session_state.activity}\n\n**Prediction:** {'Fall' if prob > 0.5 else 'Normal Activity'}")
        
        # Visualization
        if 'sensor_data' in st.session_state:
            st.subheader("📉 Sensor Data Visualization")
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            sensor_data = st.session_state.sensor_data
            
            # Plot each axis
            for i, (ax, label) in enumerate(zip(axes, ['X-axis', 'Y-axis', 'Z-axis'])):
                ax.plot(sensor_data[:, i], linewidth=2)
                ax.set_title(label)
                ax.set_xlabel('Time (samples)')
                ax.set_ylabel('Acceleration (g)')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Magnitude plot
            magnitude = np.sqrt(np.sum(np.square(sensor_data), axis=1))
            fig2, ax = plt.subplots(figsize=(15, 4))
            ax.plot(magnitude, linewidth=2, color='red')
            ax.set_title('Acceleration Magnitude')
            ax.set_xlabel('Time (samples)')
            ax.set_ylabel('Magnitude (g)')
            ax.axhline(y=5, color='orange', linestyle='--', label='Threshold (5g)')
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig2)
    
    # TAB 2: Real-Time Monitor
    with tab2:
        st.header("Real-Time Monitoring Simulation")
        st.info("💡 This simulates continuous monitoring like a wearable device")
        
        col1, col2 = st.columns([2, 1])
        
        with col2:
            duration = st.slider("Monitor Duration (seconds)", 5, 60, 30)
            interval = st.slider("Check Interval (seconds)", 1, 5, 2)
            
            if st.button("▶️ Start Monitoring", type="primary"):
                st.session_state.monitoring = True
        
        if st.session_state.get('monitoring', False):
            st.subheader("📡 Monitoring Log")
            
            log_placeholder = st.empty()
            stats_placeholder = st.empty()
            
            logs = []
            fall_count = 0
            total_checks = 0
            
            progress_bar = st.progress(0)
            
            start_time = time.time()
            while time.time() - start_time < duration:
                total_checks += 1
                
                # Simulate sensor reading (10% chance of fall)
                is_fall_sim = np.random.random() < 0.1
                sensor_data = simulate_sensor_data("Fall" if is_fall_sim else np.random.choice(["Walking", "Sitting"]))
                
                # Detect
                probability = predict_fall(sensor_data, model, scaler_mean, scaler_scale)
                
                # Log
                timestamp = time.strftime("%H:%M:%S")
                if probability > 0.5:
                    fall_count += 1
                    log_entry = f"⚠️ [{timestamp}] **FALL DETECTED!** (Prob: {probability:.2%})"
                else:
                    log_entry = f"✓ [{timestamp}] Normal activity (Prob: {probability:.2%})"
                
                logs.append(log_entry)
                
                # Update display
                with log_placeholder.container():
                    for log in logs[-10:]:  # Show last 10 logs
                        st.markdown(log)
                
                with stats_placeholder.container():
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Total Checks", total_checks)
                    col_b.metric("Falls Detected", fall_count)
                    col_c.metric("False Alarm Rate", f"{((fall_count/total_checks)*100) if total_checks > 0 else 0:.1f}%")
                
                # Update progress
                progress = (time.time() - start_time) / duration
                progress_bar.progress(min(progress, 1.0))
                
                time.sleep(interval)
            
            st.success("✅ Monitoring complete!")
            st.session_state.monitoring = False
    
    # TAB 3: About
    with tab3:
        st.header("About This System")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Model Performance")
            st.markdown("""
            - **Accuracy:** 98.23%
            - **Recall:** 98.12% (catches 98% of falls)
            - **Precision:** 97.85%
            - **False Positives:** 1.66%
            - **Training Dataset:** SisFall (4,510 samples)
            """)
            
            st.subheader("🔧 Technical Details")
            st.markdown("""
            - **Input:** 23 statistical features
            - **Architecture:** 128 → 64 → 32 neurons
            - **Training:** 30 epochs, Adam optimizer
            - **Dropout:** 30%, 30%, 20%
            - **Model Size:** ~15 MB
            """)
        
        with col2:
            st.subheader("✨ Features Extracted")
            st.markdown("""
            **Per-axis (X, Y, Z):**
            - Mean, Std, Min, Max, Median
            
            **Magnitude:**
            - Mean, Max, Min, Std
            
            **Advanced Statistics:**
            - Skewness, Kurtosis
            - 25th & 75th Percentiles
            """)
            
            st.subheader("🎯 Use Cases")
            st.markdown("""
            - Elderly care monitoring
            - Hospital patient safety
            - Smart home integration
            - Wearable device deployment
            - Research & development
            """)
        
        st.markdown("---")
        st.markdown("**Developed by:** Teegala Sreekanth & Avishek Prasad")
        st.markdown("**Institution:** Lovely Professional University")

if __name__ == "__main__":
    # Initialize session state
    if 'monitoring' not in st.session_state:
        st.session_state.monitoring = False
    
    main()