"""
ArchaeologyKit: Excavate the algorithms hidden inside neural networks.

A framework for deciphering black-box neural networks by systematically
mapping their behavior to classical algorithms.
"""

__version__ = "0.1.0"

from .model import Model
from .profiler import Profiler
from .decomposer import Decomposer
from .matcher import Matcher
from .validator import Validator

__all__ = [
    "Model",
    "Profiler", 
    "Decomposer",
    "Matcher",
    "Validator",
    "__version__",
]
