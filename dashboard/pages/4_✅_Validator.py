"""
Stage 4: Validation

Validate hypotheses through testing and prove the match.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dashboard.utils.session import init_session_state, set_validation_report
from dashboard.utils.styles import apply_custom_styles

from archaeologykit import Validator

# Page config
st.set_page_config(page_title="Validator | ArchaeologyKit", page_icon="✅", layout="wide")
apply_custom_styles()
init_session_state()

# Header
st.title("✅ Stage 4: Validation")
st.markdown("*Prove the hypothesis through testing.*")
st.markdown("---")

# Check prerequisites
if st.session_state.hypotheses is None or not st.session_state.hypotheses:
    st.warning("⚠️ No hypotheses to validate. Please run the Matcher first.")
    if st.button("Go to Matcher"):
        st.switch_page("pages/3_🎯_Matcher.py")
else:
    st.success(f"✅ Model: **{st.session_state.model_name}**")
    
    # Select hypothesis to validate
    hypotheses = st.session_state.hypotheses
    hyp_names = [f"{h.pattern.name.replace('_', ' ').title()} ({h.similarity_score*100:.0f}%)" for h in hypotheses]
    
    st.markdown("### 🔬 Select Hypothesis to Validate")
    
    selected_idx = st.selectbox(
        "Hypothesis:",
        options=range(len(hypotheses)),
        format_func=lambda i: hyp_names[i]
    )
    
    selected_hypothesis = hypotheses[selected_idx]
    
    st.info(f"**Testing**: {selected_hypothesis.pattern.name.replace('_', ' ').title()}")
    
    st.markdown("---")
    
    # Validation configuration
    col1, col2 = st.columns(2)
    with col1:
        n_samples = st.slider("Test samples", min_value=10, max_value=200, value=50)
    
    # Run validation
    if st.session_state.validation_report is None:
        if st.button("▶️ Run Validation", type="primary"):
            with st.spinner("Running validation tests..."):
                progress = st.progress(0)
                
                validator = Validator(
                    st.session_state.model,
                    selected_hypothesis
                )
                
                progress.progress(30)
                report = validator.validate(
                    n_samples=n_samples,
                    input_shape=st.session_state.input_shape
                )
                progress.progress(100)
                
                set_validation_report(report)
                st.rerun()
    
    else:
        report = st.session_state.validation_report
        
        st.markdown("### 📋 Validation Report")
        
        # Overall confidence - big display
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            confidence = report.overall_confidence * 100
            
            if confidence >= 80:
                color = "#43e97b"
                verdict = "Strong Match ✓"
            elif confidence >= 50:
                color = "#4facfe"
                verdict = "Moderate Match"
            else:
                color = "#f5576c"
                verdict = "Weak Match"
            
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
                border: 2px solid {color};
                border-radius: 20px;
                padding: 40px;
                text-align: center;
                margin: 20px 0;
            ">
                <p style="color: rgba(255,255,255,0.7); margin: 0; font-size: 14px;">Overall Confidence</p>
                <p style="color: {color}; font-size: 72px; font-weight: 700; margin: 10px 0;">{confidence:.1f}%</p>
                <p style="color: white; font-size: 18px; margin: 0;">{verdict}</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Test results
        st.markdown("### 🧪 Test Results")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Tests Run", len(report.tests))
        with col2:
            st.metric("Pass Rate", f"{report.pass_rate * 100:.0f}%")
        
        # Individual tests
        for test in report.tests:
            status = "✅" if test.passed else "❌"
            score_color = "#43e97b" if test.score > 0.7 else ("#ffbe0b" if test.score > 0.4 else "#f5576c")
            
            with st.expander(f"{status} {test.name}", expanded=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"**Type**: {test.test_type}")
                with col2:
                    st.markdown(f"**Score**: {test.score:.2f}")
                with col3:
                    st.markdown(f"**Passed**: {'Yes' if test.passed else 'No'}")
                
                if test.details:
                    st.json(test.details)
        
        st.markdown("---")
        
        # Summary
        st.markdown("### 📝 Summary")
        
        hypothesis_name = report.hypothesis.name.replace('_', ' ').title()
        
        if confidence >= 80:
            st.success(f"""
            **Conclusion**: The model strongly matches the **{hypothesis_name}** pattern.
            
            This means the neural network has learned to implement functionality 
            closely resembling the classical {hypothesis_name} algorithm.
            """)
        elif confidence >= 50:
            st.info(f"""
            **Conclusion**: The model shows moderate similarity to the **{hypothesis_name}** pattern.
            
            There's evidence of {hypothesis_name}-like behavior, but the model may implement 
            a variant or hybrid approach.
            """)
        else:
            st.warning(f"""
            **Conclusion**: The model weakly matches the **{hypothesis_name}** pattern.
            
            Consider exploring other hypotheses or investigating what unique algorithm 
            the model has learned.
            """)
        
        # Reset / Re-run
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Test Different Hypothesis"):
                st.session_state.validation_report = None
                st.rerun()
        with col2:
            if st.button("Start Over with New Model"):
                from dashboard.utils.session import clear_session
                clear_session()
                st.switch_page("pages/1_📊_Profiler.py")
