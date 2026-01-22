"""
Session state management for the dashboard.
"""

import streamlit as st


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        # Model
        "model": None,
        "model_name": None,
        "input_shape": (32,),
        
        # Stage 1: Profiler
        "signature": None,
        "profiler_results": None,
        
        # Stage 2: Decomposer
        "components": None,
        
        # Stage 3: Matcher
        "hypotheses": None,
        
        # Stage 4: Validator
        "validation_report": None,
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_session():
    """Clear all session state."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_session_state()


def get_model():
    """Get the current model from session state."""
    return st.session_state.get("model")


def set_model(model, name: str, input_shape: tuple):
    """Store a model in session state."""
    st.session_state.model = model
    st.session_state.model_name = name
    st.session_state.input_shape = input_shape
    
    # Clear downstream results when model changes
    st.session_state.signature = None
    st.session_state.profiler_results = None
    st.session_state.components = None
    st.session_state.hypotheses = None
    st.session_state.validation_report = None


def set_signature(signature, results):
    """Store profiler signature in session state."""
    st.session_state.signature = signature
    st.session_state.profiler_results = results


def set_components(components):
    """Store decomposer components in session state."""
    st.session_state.components = components


def set_hypotheses(hypotheses):
    """Store matcher hypotheses in session state."""
    st.session_state.hypotheses = hypotheses


def set_validation_report(report):
    """Store validation report in session state."""
    st.session_state.validation_report = report
