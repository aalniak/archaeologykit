"""
Stage 1: Behavioral Profiling

Probe the model's input-output behavior to characterize what it does
without looking inside.
"""

from .profiler import Profiler
from .probes import (
    Probe,
    LinearityProbe,
    FrequencyResponseProbe,
    InvarianceProbe,
    TemporalProbe,
    SensitivityProbe,
)
from .signature import BehavioralSignature

__all__ = [
    "Profiler",
    "Probe",
    "LinearityProbe",
    "FrequencyResponseProbe", 
    "InvarianceProbe",
    "TemporalProbe",
    "SensitivityProbe",
    "BehavioralSignature",
]
