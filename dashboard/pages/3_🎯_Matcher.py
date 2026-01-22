"""
Stage 3: Hypothesis Matching

Match observed behavior and structure against known algorithmic patterns.
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dashboard.utils.session import init_session_state, set_hypotheses
from dashboard.utils.styles import apply_custom_styles
from dashboard.components.hypothesis_cards import render_hypothesis_list

from archaeologykit import Matcher
from archaeologykit.matcher import PatternLibrary

# Page config
st.set_page_config(page_title="Matcher | ArchaeologyKit", page_icon="🎯", layout="wide")
apply_custom_styles()
init_session_state()

# Header
st.title("🎯 Stage 3: Hypothesis Matching")
st.markdown("*Match behavior and structure to known algorithmic patterns.*")
st.markdown("---")

# Check prerequisites
if st.session_state.signature is None:
    st.warning("⚠️ No behavioral profile. Please run the Profiler first.")
    if st.button("Go to Profiler"):
        st.switch_page("pages/1_📊_Profiler.py")
else:
    st.success(f"✅ Model: **{st.session_state.model_name}**")
    st.info("✅ Behavioral profile available")
    
    st.markdown("---")
    
    # Pattern library info
    with st.expander("📚 Pattern Library", expanded=False):
        library = PatternLibrary()
        st.markdown(f"**{len(library)} patterns available**")
        
        categories = {}
        for pattern in library.all_patterns():
            cat = pattern.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(pattern.name)
        
        for cat, patterns in categories.items():
            st.markdown(f"**{cat}**: {', '.join(p.replace('_', ' ').title() for p in patterns)}")
    
    st.markdown("---")
    
    # Run matcher
    if st.session_state.hypotheses is None:
        st.markdown("### 🔎 Find Matches")
        
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Number of hypotheses", min_value=3, max_value=10, value=5)
        
        if st.button("▶️ Run Matcher", type="primary"):
            with st.spinner("Matching against pattern library..."):
                matcher = Matcher(
                    st.session_state.signature,
                    st.session_state.components
                )
                hypotheses = matcher.find_matches(top_k=top_k)
                set_hypotheses(hypotheses)
                st.rerun()
    
    else:
        hypotheses = st.session_state.hypotheses
        
        st.markdown("### 🏆 Top Hypotheses")
        st.markdown("*Algorithms that best match the observed behavior*")
        
        render_hypothesis_list(hypotheses)
        
        st.markdown("---")
        
        # Evidence details
        with st.expander("📊 Detailed Evidence", expanded=False):
            for i, hyp in enumerate(hypotheses, 1):
                st.markdown(f"#### {i}. {hyp.pattern.name.replace('_', ' ').title()}")
                
                if hyp.evidence:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Supporting Evidence:**")
                        for e in hyp.evidence.get('supporting', []):
                            st.markdown(f"- ✅ {e}")
                    with col2:
                        st.markdown("**Against:**")
                        for e in hyp.evidence.get('against', []):
                            st.markdown(f"- ❌ {e}")
                else:
                    st.caption("No detailed evidence available")
                
                st.markdown("---")
        
        # Next step
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("Continue to Validator →", type="primary"):
                st.switch_page("pages/4_✅_Validator.py")
