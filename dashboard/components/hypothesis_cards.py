"""
Hypothesis display cards.
"""

import streamlit as st


def render_hypothesis_card(hypothesis, rank: int):
    """
    Render a styled card for an algorithm hypothesis.
    
    Args:
        hypothesis: MatchResult object
        rank: Ranking position (1-indexed)
    """
    score = hypothesis.similarity_score * 100
    behavioral = hypothesis.behavioral_match * 100
    structural = hypothesis.structural_match * 100
    
    # Determine color based on score
    if score >= 70:
        gradient = "linear-gradient(135deg, rgba(67, 233, 123, 0.15) 0%, rgba(56, 249, 215, 0.15) 100%)"
        border_color = "rgba(67, 233, 123, 0.5)"
    elif score >= 50:
        gradient = "linear-gradient(135deg, rgba(79, 172, 254, 0.15) 0%, rgba(0, 242, 254, 0.15) 100%)"
        border_color = "rgba(79, 172, 254, 0.5)"
    else:
        gradient = "linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.02) 100%)"
        border_color = "rgba(255, 255, 255, 0.2)"
    
    st.markdown(f"""
    <div style="
        background: {gradient};
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
    ">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span style="
                    background: rgba(102, 126, 234, 0.3);
                    color: white;
                    padding: 4px 12px;
                    border-radius: 20px;
                    font-size: 12px;
                    font-weight: 600;
                ">#{rank}</span>
                <h3 style="margin: 12px 0 4px 0; color: white; font-size: 22px;">
                    {hypothesis.pattern.name.replace('_', ' ').title()}
                </h3>
                <p style="color: rgba(255,255,255,0.6); margin: 0; font-size: 14px;">
                    {hypothesis.pattern.category}
                </p>
            </div>
            <div style="text-align: right;">
                <p style="font-size: 36px; font-weight: 700; color: white; margin: 0;">
                    {score:.0f}%
                </p>
                <p style="color: rgba(255,255,255,0.6); margin: 0; font-size: 12px;">Match Score</p>
            </div>
        </div>
        <div style="
            display: flex;
            gap: 20px;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid rgba(255,255,255,0.1);
        ">
            <div>
                <p style="color: rgba(255,255,255,0.5); margin: 0; font-size: 12px;">Behavioral</p>
                <p style="color: white; margin: 0; font-size: 18px; font-weight: 600;">{behavioral:.0f}%</p>
            </div>
            <div>
                <p style="color: rgba(255,255,255,0.5); margin: 0; font-size: 12px;">Structural</p>
                <p style="color: white; margin: 0; font-size: 18px; font-weight: 600;">{structural:.0f}%</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_hypothesis_list(hypotheses: list, max_display: int = 5):
    """
    Render a list of hypothesis cards.
    
    Args:
        hypotheses: List of MatchResult objects
        max_display: Maximum number to display
    """
    if not hypotheses:
        st.warning("No hypotheses found. Run the Matcher first.")
        return
    
    for i, hyp in enumerate(hypotheses[:max_display], 1):
        render_hypothesis_card(hyp, i)
