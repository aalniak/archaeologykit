"""
Stage 2: Structural Decomposition

Analyze the model's internal structure to identify functional components.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dashboard.utils.session import init_session_state, set_components
from dashboard.utils.styles import apply_custom_styles

from archaeologykit import Decomposer

# Page config
st.set_page_config(page_title="Decomposer | ArchaeologyKit", page_icon="🔧", layout="wide")
apply_custom_styles()
init_session_state()

# Header
st.title("🔧 Stage 2: Structural Decomposition")
st.markdown("*Open the box. Analyze how the model achieves its behavior.*")
st.markdown("---")

# Check prerequisites
if st.session_state.model is None:
    st.warning("⚠️ No model loaded. Please go to the Profiler page first.")
    if st.button("Go to Profiler"):
        st.switch_page("pages/1_📊_Profiler.py")
else:
    st.success(f"✅ Model: **{st.session_state.model_name}**")
    
    if st.session_state.signature:
        st.info("✅ Behavioral profile available")
    
    st.markdown("---")
    
    # Run decomposer
    if st.session_state.components is None:
        st.markdown("### 🔍 Extract Components")
        
        if st.button("▶️ Run Decomposition", type="primary"):
            with st.spinner("Analyzing model structure..."):
                decomposer = Decomposer(st.session_state.model)
                components = decomposer.extract_components()
                set_components(components)
                st.rerun()
    
    else:
        components = st.session_state.components
        
        st.markdown("### 🧩 Component Graph")
        
        # Summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Components", len(components.nodes))
        with col2:
            st.metric("Connections", len(components.edges))
        with col3:
            framework = st.session_state.model.framework
            st.metric("Framework", framework.title())
        
        st.markdown("---")
        
        # Component list
        if components.nodes:
            st.markdown("#### Identified Components")
            
            for name, node in components.nodes.items():
                with st.expander(f"📦 {name}", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Type**: {node.component_type}")
                        if node.hypothesized_role:
                            st.markdown(f"**Role**: {node.hypothesized_role}")
                    with col2:
                        if node.layer_indices:
                            st.markdown(f"**Layers**: {node.layer_indices}")
                        if node.metadata:
                            st.json(node.metadata)
        else:
            st.info("""
            **No structural information available.**
            
            This can happen when:
            - Using a pure function (no framework-specific model)
            - Model internals are not accessible
            
            The analysis will proceed using behavioral information only.
            """)
        
        # Edges/connections
        if components.edges:
            st.markdown("#### Data Flow")
            for source, target, meta in components.edges:
                st.markdown(f"- `{source}` → `{target}`")
        
        st.markdown("---")
        
        # Next step
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("Continue to Matcher →", type="primary"):
                st.switch_page("pages/3_🎯_Matcher.py")
