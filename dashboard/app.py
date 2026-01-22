"""
ArchaeologyKit Dashboard

Interactive visualization for neural network algorithm archaeology.
"""

import streamlit as st
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.session import init_session_state
from utils.styles import apply_custom_styles

# Page configuration
st.set_page_config(
    page_title="ArchaeologyKit",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply custom styling
apply_custom_styles()

# Initialize session state
init_session_state()

# Sidebar branding
with st.sidebar:
    st.markdown("""
    # 🔍 ArchaeologyKit
    
    *Excavate the algorithms hidden inside neural networks.*
    
    ---
    """)
    
    st.markdown("""
    ### How to use
    1. **Profiler** – Analyze model behavior
    2. **Decomposer** – Examine structure
    3. **Matcher** – Find matching algorithms
    4. **Validator** – Prove the hypothesis
    """)
    
    st.markdown("---")
    st.caption("v0.1.0 | [GitHub](https://github.com/archaeologykit/archaeologykit)")

# Main page content
st.title("🔍 ArchaeologyKit")
st.markdown("### Excavate the algorithms hidden inside neural networks")

st.markdown("""
---

Welcome to **ArchaeologyKit**, a framework for deciphering black-box neural networks 
by systematically mapping their behavior to classical algorithms.

#### The Four-Stage Methodology

""")

# Display the 4 stages
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 20px; border-radius: 12px; text-align: center;">
        <h3 style="color: white; margin: 0;">1. Profile</h3>
        <p style="color: rgba(255,255,255,0.8); margin: 10px 0 0 0; font-size: 14px;">
            Behavioral probing
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                padding: 20px; border-radius: 12px; text-align: center;">
        <h3 style="color: white; margin: 0;">2. Decompose</h3>
        <p style="color: rgba(255,255,255,0.8); margin: 10px 0 0 0; font-size: 14px;">
            Structural analysis
        </p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                padding: 20px; border-radius: 12px; text-align: center;">
        <h3 style="color: white; margin: 0;">3. Match</h3>
        <p style="color: rgba(255,255,255,0.8); margin: 10px 0 0 0; font-size: 14px;">
            Pattern matching
        </p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); 
                padding: 20px; border-radius: 12px; text-align: center;">
        <h3 style="color: white; margin: 0;">4. Validate</h3>
        <p style="color: rgba(255,255,255,0.8); margin: 10px 0 0 0; font-size: 14px;">
            Proof & verification
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Quick start section
st.markdown("### 🚀 Quick Start")
st.info("👈 Select **Profiler** from the sidebar to begin analyzing a model.")

# Show current session state if model is loaded
if st.session_state.get("model") is not None:
    st.success("✅ Model loaded! Navigate to the stages to explore results.")
    
    # Show summary
    st.markdown("#### Current Session")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.session_state.get("signature"):
            st.metric("Profiler", "Complete ✅")
        else:
            st.metric("Profiler", "Pending")
    
    with col2:
        if st.session_state.get("components"):
            st.metric("Decomposer", "Complete ✅")
        else:
            st.metric("Decomposer", "Pending")
    
    with col3:
        if st.session_state.get("hypotheses"):
            st.metric("Matcher", "Complete ✅")
        else:
            st.metric("Matcher", "Pending")
