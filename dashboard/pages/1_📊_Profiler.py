"""
Stage 1: Behavioral Profiling

Run probes to characterize the model's input-output behavior.
"""

import streamlit as st
import sys
from pathlib import Path

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dashboard.utils.session import init_session_state, set_model, set_signature
from dashboard.utils.styles import apply_custom_styles
from dashboard.components.model_input import model_input_widget
from dashboard.components.probe_charts import (
    plot_linearity_gauge,
    plot_frequency_response,
    plot_sensitivity_map,
    plot_temporal_fingerprint,
    plot_invariance_bars,
)

from archaeologykit import Profiler

# Page config
st.set_page_config(page_title="Profiler | ArchaeologyKit", page_icon="📊", layout="wide")
apply_custom_styles()
init_session_state()

# Header
st.title("📊 Stage 1: Behavioral Profiling")
st.markdown("*Probe the model's input-output behavior without looking inside.*")
st.markdown("---")

# Model selection section
if st.session_state.model is None:
    result = model_input_widget()
    if result[0] is not None:
        set_model(*result)
        st.rerun()
else:
    # Show current model
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.success(f"✅ Model loaded: **{st.session_state.model_name}**")
    with col2:
        st.caption(f"Input shape: {st.session_state.input_shape}")
    with col3:
        if st.button("Change Model"):
            st.session_state.model = None
            st.rerun()
    
    st.markdown("---")
    
    # Run profiler section
    if st.session_state.signature is None:
        st.markdown("### 🔬 Run Profiler")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("▶️ Run All Probes", type="primary", use_container_width=True):
                with st.spinner("Running behavioral probes..."):
                    progress = st.progress(0)
                    status = st.empty()
                    
                    profiler = Profiler(
                        st.session_state.model,
                        input_shape=st.session_state.input_shape
                    )
                    
                    # Run probes (simulating progress)
                    status.text("Running linearity probe...")
                    progress.progress(20)
                    
                    signature = profiler.run_all_probes()
                    
                    progress.progress(100)
                    status.text("Complete!")
                    
                    set_signature(signature, profiler.results)
                    st.rerun()
    
    else:
        # Display results
        signature = st.session_state.signature
        
        st.markdown("### 📈 Profiling Results")
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            is_linear = signature.is_linear
            st.metric(
                "Linear",
                "Yes ✓" if is_linear else "No ✗",
            )
        
        with col2:
            has_memory = signature.has_memory
            st.metric(
                "Has Memory",
                "Yes ✓" if has_memory else "No ✗",
            )
        
        with col3:
            is_ti = signature.is_time_invariant
            st.metric(
                "Time Invariant",
                "Yes ✓" if is_ti else ("No ✗" if is_ti is False else "Unknown"),
            )
        
        with col4:
            n_probes = len(signature.probe_results)
            st.metric("Probes Run", n_probes)
        
        st.markdown("---")
        
        # Detailed visualizations
        tabs = st.tabs(["Linearity", "Frequency Response", "Sensitivity", "Temporal", "Invariance"])
        
        with tabs[0]:
            # Linearity gauge
            linearity_result = signature.get_result("linearity")
            if linearity_result:
                score = linearity_result.result.get("linearity_score", 0)
                is_linear = linearity_result.result.get("is_linear", False)
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    fig = plot_linearity_gauge(score, is_linear)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("#### Details")
                    st.markdown(f"""
                    - **Superposition Error**: {linearity_result.result.get('superposition_error', 'N/A'):.4f}
                    - **Homogeneity Error**: {linearity_result.result.get('homogeneity_error', 'N/A'):.4f}
                    - **Classification**: {'Linear' if is_linear else 'Nonlinear'}
                    
                    A model is linear if `f(αx + βy) ≈ αf(x) + βf(y)`.
                    Score > 90% indicates strong linearity.
                    """)
            else:
                st.warning("Linearity probe not run")
        
        with tabs[1]:
            # Frequency response
            freq_result = signature.get_result("frequency_response")
            if freq_result:
                freqs = freq_result.result.get("frequencies", [])
                gains = freq_result.result.get("gains", [])
                
                if freqs and gains:
                    fig = plot_frequency_response(freqs, gains)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        is_lp = freq_result.result.get("is_lowpass", False)
                        st.metric("Lowpass", "Yes ✓" if is_lp else "No")
                    with col2:
                        is_hp = freq_result.result.get("is_highpass", False)
                        st.metric("Highpass", "Yes ✓" if is_hp else "No")
                    with col3:
                        is_bp = freq_result.result.get("is_bandpass", False)
                        st.metric("Bandpass", "Yes ✓" if is_bp else "No")
            else:
                st.warning("Frequency response probe not run")
        
        with tabs[2]:
            # Sensitivity map
            sens_result = signature.get_result("sensitivity")
            if sens_result:
                sens_map = sens_result.result.get("sensitivity_map", [])
                if sens_map:
                    fig = plot_sensitivity_map(sens_map)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("#### Most Sensitive Inputs")
                    most_sens = sens_result.result.get("most_sensitive_dims", [])
                    st.write(f"Dimensions: {most_sens}")
            else:
                st.warning("Sensitivity probe not run")
        
        with tabs[3]:
            # Temporal fingerprint
            temp_result = signature.get_result("temporal")
            if temp_result:
                impulse = temp_result.result.get("impulse_response", [])
                corr = temp_result.result.get("correlation_by_delay", [])
                
                if impulse and corr:
                    fig = plot_temporal_fingerprint(impulse, corr)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        horizon = temp_result.result.get("memory_horizon", 0)
                        st.metric("Memory Horizon", f"{horizon} samples")
                    with col2:
                        is_causal = temp_result.result.get("is_causal", True)
                        st.metric("Causal", "Yes ✓" if is_causal else "No")
            else:
                st.warning("Temporal probe not run")
        
        with tabs[4]:
            # Invariance profile
            inv_result = signature.get_result("invariance")
            if inv_result:
                fig = plot_invariance_bars(inv_result.result)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Invariance probe not run")
        
        st.markdown("---")
        
        # Next step
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("Continue to Decomposer →", type="primary"):
                st.switch_page("pages/2_🔧_Decomposer.py")
