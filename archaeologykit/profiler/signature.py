"""
Behavioral Signature: The output of Stage 1 profiling.

A structured representation of a model's observed behavior.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class ProbeResult:
    """Result from a single probe."""
    probe_name: str
    probe_type: str
    result: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    
    def __repr__(self) -> str:
        return f"ProbeResult({self.probe_name}: {self.probe_type})"


@dataclass
class BehavioralSignature:
    """
    Complete behavioral signature of a model.
    
    This is the output of Stage 1 (Behavioral Profiling) and serves as
    input to Stage 3 (Hypothesis Matching).
    
    Attributes:
        probe_results: List of all probe results
        summary: High-level summary statistics
        transfer_characteristics: Input-output relationship properties
        invariance_profile: What transformations the model ignores
        temporal_fingerprint: Memory and temporal dynamics
        sensitivity_map: Which inputs matter most
    """
    
    probe_results: List[ProbeResult] = field(default_factory=list)
    
    # Summary statistics
    summary: Dict[str, Any] = field(default_factory=dict)
    
    # Key derived properties
    transfer_characteristics: Dict[str, Any] = field(default_factory=dict)
    invariance_profile: Dict[str, Any] = field(default_factory=dict)
    temporal_fingerprint: Dict[str, Any] = field(default_factory=dict)
    sensitivity_map: Optional[np.ndarray] = None
    
    def add_result(self, result: ProbeResult) -> None:
        """Add a probe result to the signature."""
        self.probe_results.append(result)
        
    def get_results_by_type(self, probe_type: str) -> List[ProbeResult]:
        """Get all probe results of a specific type."""
        return [r for r in self.probe_results if r.probe_type == probe_type]
    
    def get_result(self, probe_name: str) -> Optional[ProbeResult]:
        """Get a specific probe result by name."""
        for r in self.probe_results:
            if r.probe_name == probe_name:
                return r
        return None
    
    @property
    def is_linear(self) -> Optional[bool]:
        """Check if model exhibits linear behavior."""
        # First try to get by probe name (more reliable)
        linearity_result = self.get_result("linearity")
        if linearity_result and "is_linear" in linearity_result.result:
            return linearity_result.result["is_linear"]
        if linearity_result and "linearity_score" in linearity_result.result:
            return linearity_result.result["linearity_score"] > 0.9
        # Fallback: look for any mathematical probes with linearity info
        math_results = self.get_results_by_type("mathematical")
        for r in math_results:
            if "is_linear" in r.result:
                return r.result["is_linear"]
            if "linearity_score" in r.result:
                return r.result["linearity_score"] > 0.9
        return None
    
    @property
    def is_time_invariant(self) -> Optional[bool]:
        """Check if model is time/shift invariant."""
        invariance_results = self.get_results_by_type("invariance")
        for r in invariance_results:
            if r.probe_name == "shift_invariance":
                return r.result.get("is_invariant", None)
        return None
    
    @property
    def has_memory(self) -> Optional[bool]:
        """Check if model has temporal memory."""
        temporal_results = self.get_results_by_type("temporal")
        if not temporal_results:
            return None
        for r in temporal_results:
            if "memory_horizon" in r.result:
                return r.result["memory_horizon"] > 0
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert signature to dictionary for serialization."""
        return {
            "probe_results": [
                {
                    "probe_name": r.probe_name,
                    "probe_type": r.probe_type,
                    "result": r.result,
                    "metadata": r.metadata,
                    "confidence": r.confidence,
                }
                for r in self.probe_results
            ],
            "summary": self.summary,
            "transfer_characteristics": self.transfer_characteristics,
            "invariance_profile": self.invariance_profile,
            "temporal_fingerprint": self.temporal_fingerprint,
            "is_linear": self.is_linear,
            "is_time_invariant": self.is_time_invariant,
            "has_memory": self.has_memory,
        }
    
    def __repr__(self) -> str:
        return (
            f"BehavioralSignature("
            f"probes={len(self.probe_results)}, "
            f"linear={self.is_linear}, "
            f"time_invariant={self.is_time_invariant}, "
            f"has_memory={self.has_memory})"
        )
