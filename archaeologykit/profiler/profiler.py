"""
Profiler: Main orchestrator for Stage 1 behavioral profiling.
"""

from typing import Any, Dict, List, Optional, Tuple, Type
import numpy as np

from ..model import Model
from .probes import (
    Probe,
    LinearityProbe,
    FrequencyResponseProbe,
    InvarianceProbe,
    TemporalProbe,
    SensitivityProbe,
)
from .signature import BehavioralSignature, ProbeResult


class Profiler:
    """
    Orchestrates behavioral profiling of a model.
    
    Runs a suite of probes to characterize the model's input-output behavior
    and produces a BehavioralSignature.
    
    Example:
        >>> profiler = Profiler(model)
        >>> signature = profiler.run_all_probes()
        >>> print(signature.is_linear)
    """
    
    # Default probes to run
    DEFAULT_PROBES: List[Type[Probe]] = [
        LinearityProbe,
        FrequencyResponseProbe,
        InvarianceProbe,
        TemporalProbe,
        SensitivityProbe,
    ]
    
    def __init__(
        self,
        model: Model,
        input_shape: Optional[Tuple[int, ...]] = None,
        probes: Optional[List[Probe]] = None,
    ):
        """
        Initialize the profiler.
        
        Args:
            model: The model to profile
            input_shape: Expected input shape (will try to infer if not provided)
            probes: Custom list of probe instances (uses defaults if not provided)
        """
        self.model = model
        self.input_shape = input_shape or model.input_shape or (32,)
        self._probes = probes or [P() for P in self.DEFAULT_PROBES]
        self._results: List[ProbeResult] = []
        
    def add_probe(self, probe: Probe) -> "Profiler":
        """
        Add a probe to the profiler.
        
        Args:
            probe: Probe instance to add
            
        Returns:
            self (for chaining)
        """
        self._probes.append(probe)
        return self
    
    def remove_probe(self, probe_name: str) -> "Profiler":
        """
        Remove a probe by name.
        
        Args:
            probe_name: Name of the probe to remove
            
        Returns:
            self (for chaining)
        """
        self._probes = [p for p in self._probes if p.name != probe_name]
        return self
    
    def run_probe(
        self,
        probe: Probe,
        **kwargs
    ) -> ProbeResult:
        """
        Run a single probe.
        
        Args:
            probe: The probe to run
            **kwargs: Additional arguments to pass to the probe
            
        Returns:
            ProbeResult from the probe
        """
        # Merge default kwargs with provided ones
        default_kwargs = {"input_shape": self.input_shape}
        merged_kwargs = {**default_kwargs, **kwargs}
        
        result = probe.run(self.model, **merged_kwargs)
        self._results.append(result)
        return result
    
    def run_all_probes(
        self,
        verbose: bool = False,
        **kwargs
    ) -> BehavioralSignature:
        """
        Run all configured probes and build a behavioral signature.
        
        Args:
            verbose: If True, print progress
            **kwargs: Additional arguments to pass to all probes
            
        Returns:
            Complete BehavioralSignature
        """
        self._results = []
        
        for probe in self._probes:
            if verbose:
                print(f"Running probe: {probe.name}...")
            
            try:
                result = self.run_probe(probe, **kwargs)
                if verbose:
                    print(f"  ✓ {probe.name} complete")
            except Exception as e:
                if verbose:
                    print(f"  ✗ {probe.name} failed: {e}")
                # Add failed result
                self._results.append(ProbeResult(
                    probe_name=probe.name,
                    probe_type=probe.probe_type,
                    result={"error": str(e)},
                    confidence=0.0,
                ))
        
        return self._build_signature()
    
    def _build_signature(self) -> BehavioralSignature:
        """
        Build a BehavioralSignature from collected probe results.
        
        Returns:
            Complete BehavioralSignature
        """
        signature = BehavioralSignature(probe_results=self._results.copy())
        
        # Build summary
        signature.summary = {
            "n_probes_run": len(self._results),
            "n_probes_successful": sum(1 for r in self._results if r.confidence > 0),
            "probe_types": list(set(r.probe_type for r in self._results)),
        }
        
        # Extract transfer characteristics
        linearity_result = signature.get_result("linearity")
        freq_result = signature.get_result("frequency_response")
        
        if linearity_result:
            signature.transfer_characteristics["linearity"] = linearity_result.result
        if freq_result:
            signature.transfer_characteristics["frequency_response"] = freq_result.result
        
        # Extract invariance profile
        invariance_result = signature.get_result("invariance")
        if invariance_result:
            signature.invariance_profile = invariance_result.result
        
        # Extract temporal fingerprint
        temporal_result = signature.get_result("temporal")
        if temporal_result:
            signature.temporal_fingerprint = temporal_result.result
        
        # Extract sensitivity map
        sensitivity_result = signature.get_result("sensitivity")
        if sensitivity_result and "sensitivity_map" in sensitivity_result.result:
            signature.sensitivity_map = np.array(sensitivity_result.result["sensitivity_map"])
        
        return signature
    
    def run_quick_profile(self, **kwargs) -> BehavioralSignature:
        """
        Run a quick profile with only essential probes.
        
        Faster than run_all_probes, good for initial exploration.
        
        Returns:
            BehavioralSignature with essential probes only
        """
        quick_probes = [
            LinearityProbe(n_samples=20),
            SensitivityProbe(),
        ]
        
        original_probes = self._probes
        self._probes = quick_probes
        
        try:
            signature = self.run_all_probes(**kwargs)
        finally:
            self._probes = original_probes
        
        return signature
    
    @property
    def results(self) -> List[ProbeResult]:
        """Get all collected probe results."""
        return self._results.copy()
    
    def __repr__(self) -> str:
        probe_names = [p.name for p in self._probes]
        return f"Profiler(probes={probe_names}, input_shape={self.input_shape})"
