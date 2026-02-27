import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import time
from pathlib import Path

# --- CONFIGURATION ---
st.set_page_config(page_title="PMX Industrial Dashboard", page_icon="🚀", layout="wide")
API_BASE_URL = "http://localhost:8000/api/v1"

# Custom CSS for modern look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #30363d;
    }
    .sidebar .sidebar-content {
        background-image: linear-gradient(#2e7bcf,#2e7bcf);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- CACHED DATA LOADING ---
@st.cache_data
def load_cmapss_test_data(subset="FD001"):
    try:
        column_names = ['unit_nr', 'time_cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3']
        sensor_columns = [f'sensor_{i}' for i in range(1, 27)]
        cols = column_names + sensor_columns
        
        file_path = Path(f"CMAPSSData/test_{subset}.txt")
        if not file_path.exists():
             st.error(f"Data file {file_path} not found!")
             return None
             
        df = pd.read_csv(file_path, sep=r'\s+', header=None, names=cols)
        
        # Load Truth Data
        truth_path = Path(f"CMAPSSData/RUL_{subset}.txt")
        if truth_path.exists():
            truth = pd.read_csv(truth_path, header=None, names=['Truth_RUL'])
            truth['unit_nr'] = range(1, len(truth) + 1)
            return df, truth
        return df, None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None

# --- APP LOGIC ---
def main():
    st.title("🚀 Industrial Predictive Maintenance Dashboard")
    st.markdown("### Real-time Sensor Monitoring & RUL Forecasting (Dataset: FD001)")

    # 1. Load Data
    full_test_df, truth_df = load_cmapss_test_data()
    if full_test_df is None:
        return

    # Sidebar: Model & Engine Selection
    st.sidebar.header("🛠 Configuration")
    model_type = st.sidebar.selectbox("Select Prediction Model", ["ensemble", "random_forest", "lstm"], format_func=lambda x: x.upper())
    
    unique_engines = full_test_df['unit_nr'].unique()
    engine_id = st.sidebar.selectbox("Select Engine ID", unique_engines)
    
    # 2. Get Engine-specific Data
    engine_data = full_test_df[full_test_df['unit_nr'] == engine_id].copy()
    latest_cycle = int(engine_data['time_cycle'].max())
    
    # Optional: allow cycle selection
    target_cycle = st.sidebar.slider("Select Operational Cycle", 1, latest_cycle, latest_cycle)
    current_data_view = engine_data[engine_data['time_cycle'] <= target_cycle]
    latest_row = current_data_view.iloc[-1]

    # --- TOP ROW: KPI METRICS ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Engine", f"#{engine_id}")
    with col2:
        st.metric("Total Cycles", f"{target_cycle}")
    with col3:
        actual_rul = "N/A"
        if truth_df is not None:
             actual_rul = int(truth_df[truth_df['unit_nr'] == engine_id]['Truth_RUL'].values[0])
        st.metric("Actual RUL (Target)", actual_rul)
    with col4:
        health_status = "STABLE" if target_cycle < (latest_cycle * 0.7) else "DEGRADING"
        st.metric("Condition", health_status, delta="Warning" if health_status == "DEGRADING" else "Stable")

    st.divider()

    # --- TABBED VIEW ---
    tab1, tab2, tab3 = st.tabs(["📊 Sensor Trends", "🔮 RUL Prediction", "📋 Engine Logs"])

    with tab1:
        st.subheader("Sensor Telemetry")
        # Filter dead sensors (those with no variance in FD001)
        dead_sensors = [1, 5, 10, 16, 18, 19]
        active_sensors = [i for i in range(1, 22) if i not in dead_sensors]
        
        selected_sensors = st.multiselect("Select Sensors to Visualize", 
                                        [f"sensor_{i}" for i in active_sensors], 
                                        default=[f"sensor_{i}" for i in [2, 3, 4, 11]])
        
        if selected_sensors:
            fig = make_subplots(rows=len(selected_sensors), cols=1, shared_xaxes=True, vertical_spacing=0.02)
            for i, s_col in enumerate(selected_sensors):
                fig.add_trace(go.Scatter(x=current_data_view['time_cycle'], y=current_data_view[s_col], name=s_col), row=i+1, col=1)
                fig.update_yaxes(title_text=s_col, row=i+1, col=1)
            
            fig.update_layout(height=150*len(selected_sensors), template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please select at least one sensor.")

    with tab2:
        st.subheader("Compute Remaining Useful Life")
        predict_btn = st.button("🚀 PREDICT TRUE RUL", type="primary", use_container_width=True)
        
        if predict_btn:
            with st.spinner("Analyzing engine degradation patterns..."):
                try:
                    # Sanitize data for API (Prevent NaN serialization error)
                    clean_data = current_data_view.fillna(0.0)
                    
                    # Prepare Request Payload matching backend schema (26 sensors)
                    history_data = []
                    for _, row in clean_data.iterrows():
                        sensors_list = []
                        for s_idx in range(1, 27):
                            s_name = f'sensor_{s_idx}'
                            s_val = float(row[s_name]) if s_name in row else 0.0
                            sensors_list.append({"sensor_id": str(s_idx), "value": s_val})
                        
                        history_data.append({
                            "unit_id": int(engine_id),
                            "time_cycle": int(row['time_cycle']),
                            "operational_settings": {
                                "setting_1": float(row['op_setting_1']),
                                "setting_2": float(row['op_setting_2']),
                                "setting_3": float(row['op_setting_3'])
                            },
                            "sensor_data": sensors_list
                        })

                    payload = {
                        "subset": "FD001",
                        "model_type": model_type,
                        "engine_data": history_data
                    }

                    res = requests.post(f"{API_BASE_URL}/predict", json=payload)
                    
                    if res.status_code == 200:
                        prediction_data = res.json()
                        predicted_rul = prediction_data['predictions'][-1]
                        confidence = float(prediction_data['confidence_scores'][-1]) * 100
                        
                        # --- RESULTS UI ---
                        res_col1, res_col2 = st.columns(2)
                        with res_col1:
                             st.success(f"### Predicted RUL: {predicted_rul:.2f} cycles")
                             st.info(f"**Confidence Level:** {confidence:.1f}%")
                             st.write(f"**Backend Processing Time:** {prediction_data['processing_time']:.4f}s")
                        
                        with res_col2:
                             # Gauge Chart
                             fig_gauge = go.Figure(go.Indicator(
                                 mode = "gauge+number",
                                 value = predicted_rul,
                                 domain = {'x': [0, 1], 'y': [0, 1]},
                                 title = {'text': "Cycles Remaining"},
                                 gauge = {
                                     'axis': {'range': [None, 200]},
                                     'bar': {'color': "#2e7bcf"},
                                     'steps': [
                                         {'range': [0, 30], 'color': "red"},
                                         {'range': [30, 60], 'color': "orange"},
                                         {'range': [60, 200], 'color': "green"}]
                                 }
                             ))
                             fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#0e1117", font={'color': "white"})
                             st.plotly_chart(fig_gauge)

                        # Maintenance Alerts
                        if predicted_rul < 30:
                             st.error("🚨 **CRITICAL ALERT:** Maintenance recommended within 24 hours.")
                        elif predicted_rul < 60:
                             st.warning("⚠️ **WATCH:** Engine showing signs of wear. Plan inspection in next 7-10 days.")
                        else:
                             st.success("✅ **STABLE:** No immediate maintenance required.")

                    else:
                        st.error(f"Backend API Error: {res.text}")
                except Exception as e:
                    st.error(f"Frontend connection error: {e}")

    with tab3:
        st.subheader("Raw Data Stream")
        st.dataframe(current_data_view.tail(20), use_container_width=True)
        csv = current_data_view.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Engine History", csv, f"engine_{engine_id}_cycle_{target_cycle}.csv", "text/csv")

if __name__ == "__main__":
    from plotly.subplots import make_subplots
    main()