"""
Model input component for selecting or defining models.
"""

import numpy as np
import streamlit as st
import sys
from pathlib import Path

# Add parent for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from archaeologykit import Model


def create_demo_models():
    """Create dictionary of demo models."""
    
    def moving_average_filter():
        """Moving average (low-pass) filter."""
        kernel_size = 5
        kernel = np.ones(kernel_size) / kernel_size
        
        def forward(x):
            x = x.flatten()
            result = np.convolve(x, kernel, mode='same')
            return result.reshape(1, -1)
        
        return forward
    
    def linear_transform():
        """Simple linear transformation."""
        np.random.seed(42)
        W = np.random.randn(32, 32).astype(np.float32) * 0.1
        b = np.random.randn(32).astype(np.float32) * 0.01
        
        def forward(x):
            x = x.flatten()
            return (W @ x + b).reshape(1, -1)
        
        return forward
    
    def relu_network():
        """Simple ReLU nonlinear network."""
        np.random.seed(42)
        W = np.random.randn(32, 32).astype(np.float32) * 0.1
        
        def forward(x):
            x = x.flatten()
            return np.maximum(0, W @ x).reshape(1, -1)
        
        return forward
    
    def highpass_filter():
        """Difference (high-pass) filter."""
        def forward(x):
            x = x.flatten()
            result = np.zeros_like(x)
            result[1:] = x[1:] - x[:-1]
            return result.reshape(1, -1)
        
        return forward
    
    def identity():
        """Identity function (passthrough)."""
        def forward(x):
            return x
        
        return forward
    
    return {
        "Moving Average (Lowpass)": {
            "fn": moving_average_filter(),
            "input_shape": (32,),
            "description": "A simple 5-point moving average filter. Expected to be linear with memory."
        },
        "Linear Transform": {
            "fn": linear_transform(),
            "input_shape": (32,),
            "description": "Random linear matrix transformation with bias. Expected to be linear."
        },
        "ReLU Network": {
            "fn": relu_network(),
            "input_shape": (32,),
            "description": "Linear transform followed by ReLU activation. Expected to be nonlinear."
        },
        "Highpass Filter": {
            "fn": highpass_filter(),
            "input_shape": (32,),
            "description": "First difference filter. Expected to be linear, highpass characteristics."
        },
        "Identity": {
            "fn": identity(),
            "input_shape": (32,),
            "description": "Passthrough function. Perfectly linear, no filtering."
        },
    }


def model_input_widget():
    """
    Display model selection/input widget.
    
    Returns:
        tuple: (Model, name, input_shape) or (None, None, None) if not selected
    """
    st.markdown("### 📥 Select Model")
    
    demo_models = create_demo_models()
    
    # Model selection
    model_choice = st.selectbox(
        "Choose a demo model:",
        options=list(demo_models.keys()),
        help="Select a pre-built demo model to analyze"
    )
    
    if model_choice:
        model_info = demo_models[model_choice]
        
        # Show description
        st.info(f"**{model_choice}**: {model_info['description']}")
        
        # Input shape configuration
        col1, col2 = st.columns([1, 2])
        with col1:
            input_dim = st.number_input(
                "Input dimension:",
                min_value=4,
                max_value=256,
                value=model_info['input_shape'][0],
                step=4,
            )
        
        # Create model button
        if st.button("Load Model", type="primary", use_container_width=True):
            with st.spinner("Loading model..."):
                model = Model.from_callable(
                    model_info['fn'],
                    input_shape=(input_dim,),
                    output_shape=(input_dim,),
                )
                return model, model_choice, (input_dim,)
    
    return None, None, None
