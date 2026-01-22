"""
Probe result visualizations using Plotly.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


def plot_linearity_gauge(linearity_score: float, is_linear: bool):
    """
    Create a gauge chart for linearity score.
    
    Args:
        linearity_score: Score from 0 to 1
        is_linear: Boolean classification
    """
    color = "#43e97b" if is_linear else "#f5576c"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=linearity_score * 100,
        number={'suffix': "%", 'font': {'size': 48, 'color': 'white'}},
        title={'text': "Linearity Score", 'font': {'size': 18, 'color': 'rgba(255,255,255,0.7)'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'rgba(255,255,255,0.5)'},
            'bar': {'color': color},
            'bgcolor': 'rgba(255,255,255,0.1)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 90], 'color': 'rgba(255,255,255,0.05)'},
                {'range': [90, 100], 'color': 'rgba(67, 233, 123, 0.2)'},
            ],
            'threshold': {
                'line': {'color': "#43e97b", 'width': 2},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig


def plot_frequency_response(frequencies: list, gains: list):
    """
    Create a Bode-style magnitude plot.
    
    Args:
        frequencies: List of frequency values
        gains: List of gain values at each frequency
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=frequencies,
        y=gains,
        mode='lines',
        name='Gain',
        line=dict(color='#667eea', width=3),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.2)'
    ))
    
    # Add -3dB line
    max_gain = max(gains) if gains else 1
    cutoff_level = max_gain / np.sqrt(2)
    fig.add_hline(
        y=cutoff_level,
        line_dash="dash",
        line_color="rgba(255,255,255,0.3)",
        annotation_text="-3dB",
        annotation_position="right"
    )
    
    fig.update_layout(
        title="Frequency Response",
        xaxis_title="Frequency (normalized)",
        yaxis_title="Gain",
        xaxis_type="log",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        height=350,
        margin=dict(l=60, r=20, t=60, b=60)
    )
    
    return fig


def plot_sensitivity_map(sensitivity_map: list):
    """
    Create a heatmap of input sensitivities.
    
    Args:
        sensitivity_map: List of sensitivity values per input dimension
    """
    n = len(sensitivity_map)
    
    # Reshape to 2D for visualization
    side = int(np.ceil(np.sqrt(n)))
    padded = np.zeros(side * side)
    padded[:n] = sensitivity_map
    matrix = padded.reshape(side, side)
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        colorscale=[
            [0, 'rgba(26, 31, 46, 1)'],
            [0.5, 'rgba(102, 126, 234, 0.7)'],
            [1, 'rgba(118, 75, 162, 1)']
        ],
        showscale=True,
        colorbar=dict(
            title="Sensitivity",
            titlefont=dict(color='white'),
            tickfont=dict(color='white')
        )
    ))
    
    fig.update_layout(
        title="Input Sensitivity Map",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=350,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig


def plot_temporal_fingerprint(impulse_response: list, correlation_by_delay: list):
    """
    Create temporal analysis charts.
    
    Args:
        impulse_response: Impulse response of the model
        correlation_by_delay: Correlation values at different delays
    """
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Impulse Response", "Delay Correlation")
    )
    
    # Impulse response
    fig.add_trace(
        go.Scatter(
            y=impulse_response[:50],  # First 50 samples
            mode='lines',
            name='Impulse Response',
            line=dict(color='#4facfe', width=2)
        ),
        row=1, col=1
    )
    
    # Correlation by delay
    fig.add_trace(
        go.Scatter(
            y=correlation_by_delay,
            mode='lines+markers',
            name='Correlation',
            line=dict(color='#43e97b', width=2),
            marker=dict(size=4)
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300,
        showlegend=False,
        margin=dict(l=60, r=20, t=60, b=60)
    )
    
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.1)', showgrid=True)
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.1)', showgrid=True)
    
    return fig


def plot_invariance_bars(invariance_results: dict):
    """
    Create bar chart showing invariance test results.
    
    Args:
        invariance_results: Dict with invariance test results
    """
    invariances = ['Shift', 'Scale', 'Permutation']
    values = [
        1 - min(invariance_results.get('shift_error', 1), 1),
        1 - min(invariance_results.get('scale_error', 1), 1),
        1 - min(invariance_results.get('permutation_error', 1), 1),
    ]
    colors = [
        '#43e97b' if invariance_results.get('shift_invariant', False) else '#f5576c',
        '#43e97b' if invariance_results.get('scale_invariant', False) else '#f5576c',
        '#43e97b' if invariance_results.get('permutation_invariant', False) else '#f5576c',
    ]
    
    fig = go.Figure(data=[
        go.Bar(
            x=invariances,
            y=values,
            marker_color=colors,
            text=[f"{v*100:.0f}%" for v in values],
            textposition='outside',
            textfont=dict(color='white')
        )
    ])
    
    fig.update_layout(
        title="Invariance Profile",
        yaxis_title="Invariance Score",
        yaxis_range=[0, 1.1],
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        height=300,
        margin=dict(l=60, r=20, t=60, b=60)
    )
    
    return fig
