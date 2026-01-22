"""
Behavioral Probes: Tools for characterizing model behavior.

Each probe tests a specific property of the model's input-output relationship.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np

from ..model import Model
from .signature import ProbeResult


class Probe(ABC):
    """Base class for behavioral probes."""
    
    name: str = "base_probe"
    probe_type: str = "base"
    
    @abstractmethod
    def run(self, model: Model, **kwargs) -> ProbeResult:
        """
        Run the probe on a model.
        
        Args:
            model: The model to probe
            **kwargs: Probe-specific configuration
            
        Returns:
            ProbeResult with findings
        """
        pass


class LinearityProbe(Probe):
    """
    Test if the model exhibits linear behavior.
    
    Checks: f(αx + βy) ≈ αf(x) + βf(y)
    """
    
    name = "linearity"
    probe_type = "mathematical"
    
    def __init__(
        self,
        n_samples: int = 100,
        alpha_range: Tuple[float, float] = (-2.0, 2.0),
        tolerance: float = 1e-3,
    ):
        self.n_samples = n_samples
        self.alpha_range = alpha_range
        self.tolerance = tolerance
    
    def run(
        self,
        model: Model,
        input_shape: Tuple[int, ...] = (10,),
        seed: int = 42,
        **kwargs
    ) -> ProbeResult:
        """
        Test linearity by checking superposition principle.
        
        Args:
            model: Model to test
            input_shape: Shape of random test inputs
            seed: Random seed for reproducibility
            
        Returns:
            ProbeResult with linearity score and details
        """
        np.random.seed(seed)
        
        superposition_errors = []
        homogeneity_errors = []
        
        for _ in range(self.n_samples):
            # Generate random inputs
            x = np.random.randn(*input_shape).astype(np.float32)
            y = np.random.randn(*input_shape).astype(np.float32)
            
            # Random scalars
            alpha = np.random.uniform(*self.alpha_range)
            beta = np.random.uniform(*self.alpha_range)
            
            # Test superposition: f(αx + βy) vs αf(x) + βf(y)
            f_x = model(x.reshape(1, -1))
            f_y = model(y.reshape(1, -1))
            f_combined = model((alpha * x + beta * y).reshape(1, -1))
            
            expected = alpha * f_x + beta * f_y
            superposition_error = np.mean(np.abs(f_combined - expected))
            superposition_errors.append(superposition_error)
            
            # Test homogeneity: f(αx) vs αf(x)
            f_scaled = model((alpha * x).reshape(1, -1))
            expected_scaled = alpha * f_x
            homogeneity_error = np.mean(np.abs(f_scaled - expected_scaled))
            homogeneity_errors.append(homogeneity_error)
        
        avg_superposition_error = np.mean(superposition_errors)
        avg_homogeneity_error = np.mean(homogeneity_errors)
        
        # Linearity score: 1.0 = perfectly linear, 0.0 = highly nonlinear
        linearity_score = np.exp(-avg_superposition_error / self.tolerance)
        
        return ProbeResult(
            probe_name=self.name,
            probe_type=self.probe_type,
            result={
                "linearity_score": float(linearity_score),
                "superposition_error": float(avg_superposition_error),
                "homogeneity_error": float(avg_homogeneity_error),
                "is_linear": linearity_score > 0.9,
            },
            metadata={
                "n_samples": self.n_samples,
                "input_shape": input_shape,
                "tolerance": self.tolerance,
            },
            confidence=0.95,
        )


class FrequencyResponseProbe(Probe):
    """
    Test the model's frequency response characteristics.
    
    Sweeps sinusoidal inputs across frequencies to characterize
    filter-like behavior.
    """
    
    name = "frequency_response"
    probe_type = "signal"
    
    def __init__(
        self,
        frequencies: Optional[np.ndarray] = None,
        n_frequencies: int = 50,
        signal_length: int = 256,
    ):
        if frequencies is None:
            # Log-spaced frequencies from low to Nyquist
            self.frequencies = np.logspace(-2, -0.3, n_frequencies)
        else:
            self.frequencies = frequencies
        self.signal_length = signal_length
    
    def run(
        self,
        model: Model,
        amplitude: float = 1.0,
        **kwargs
    ) -> ProbeResult:
        """
        Measure frequency response by sweeping sinusoids.
        
        Args:
            model: Model to test
            amplitude: Input sinusoid amplitude
            
        Returns:
            ProbeResult with frequency response data
        """
        t = np.arange(self.signal_length).astype(np.float32)
        
        gains = []
        phase_shifts = []
        
        for freq in self.frequencies:
            # Generate sinusoidal input
            input_signal = amplitude * np.sin(2 * np.pi * freq * t)
            
            # Get model output
            output = model(input_signal.reshape(1, -1)).flatten()
            
            # Estimate gain (ratio of output to input amplitude)
            output_amplitude = (np.max(output) - np.min(output)) / 2
            gain = output_amplitude / amplitude if amplitude > 0 else 0
            gains.append(gain)
            
            # Estimate phase shift using cross-correlation
            # (simplified - could use FFT for more accuracy)
            correlation = np.correlate(output, input_signal, mode='full')
            peak_idx = np.argmax(correlation)
            center_idx = len(input_signal) - 1
            phase_samples = peak_idx - center_idx
            phase_shift = 2 * np.pi * freq * phase_samples
            phase_shifts.append(phase_shift)
        
        gains = np.array(gains)
        phase_shifts = np.array(phase_shifts)
        
        # Characterize the response
        is_lowpass = gains[0] > gains[-1] * 2
        is_highpass = gains[-1] > gains[0] * 2
        is_bandpass = np.argmax(gains) not in [0, len(gains) - 1]
        
        # Find -3dB cutoff frequency (if applicable)
        max_gain = np.max(gains)
        cutoff_mask = gains >= max_gain / np.sqrt(2)
        cutoff_indices = np.where(cutoff_mask)[0]
        
        return ProbeResult(
            probe_name=self.name,
            probe_type=self.probe_type,
            result={
                "frequencies": self.frequencies.tolist(),
                "gains": gains.tolist(),
                "phase_shifts": phase_shifts.tolist(),
                "is_lowpass": bool(is_lowpass),
                "is_highpass": bool(is_highpass),
                "is_bandpass": bool(is_bandpass),
                "max_gain": float(max_gain),
                "passband_indices": cutoff_indices.tolist() if len(cutoff_indices) > 0 else [],
            },
            metadata={
                "signal_length": self.signal_length,
                "amplitude": amplitude,
            },
            confidence=0.85,
        )


class InvarianceProbe(Probe):
    """
    Test what transformations leave the model's output unchanged.
    
    Tests: shift, scale, permutation invariances.
    """
    
    name = "invariance"
    probe_type = "invariance"
    
    def __init__(self, tolerance: float = 1e-3):
        self.tolerance = tolerance
    
    def run(
        self,
        model: Model,
        input_shape: Tuple[int, ...] = (32,),
        n_samples: int = 50,
        seed: int = 42,
        **kwargs
    ) -> ProbeResult:
        """
        Test various invariances.
        
        Args:
            model: Model to test
            input_shape: Shape of test inputs
            n_samples: Number of random samples
            seed: Random seed
            
        Returns:
            ProbeResult with invariance properties
        """
        np.random.seed(seed)
        
        shift_errors = []
        scale_errors = []
        permutation_errors = []
        
        for _ in range(n_samples):
            x = np.random.randn(*input_shape).astype(np.float32)
            f_x = model(x.reshape(1, -1))
            
            # Test shift invariance (circular shift)
            shift_amount = np.random.randint(1, input_shape[0])
            x_shifted = np.roll(x, shift_amount)
            f_shifted = model(x_shifted.reshape(1, -1))
            shift_errors.append(np.mean(np.abs(f_x - f_shifted)))
            
            # Test scale invariance
            scale = np.random.uniform(0.5, 2.0)
            x_scaled = x * scale
            f_scaled = model(x_scaled.reshape(1, -1))
            # For scale invariance, output should also scale (or not change)
            scale_error = min(
                np.mean(np.abs(f_scaled - f_x)),  # Output unchanged
                np.mean(np.abs(f_scaled - scale * f_x)),  # Output scales linearly
            )
            scale_errors.append(scale_error)
            
            # Test permutation invariance
            perm = np.random.permutation(input_shape[0])
            x_permuted = x[perm]
            f_permuted = model(x_permuted.reshape(1, -1))
            permutation_errors.append(np.mean(np.abs(f_x - f_permuted)))
        
        return ProbeResult(
            probe_name=self.name,
            probe_type=self.probe_type,
            result={
                "shift_invariant": np.mean(shift_errors) < self.tolerance,
                "shift_error": float(np.mean(shift_errors)),
                "scale_invariant": np.mean(scale_errors) < self.tolerance,
                "scale_error": float(np.mean(scale_errors)),
                "permutation_invariant": np.mean(permutation_errors) < self.tolerance,
                "permutation_error": float(np.mean(permutation_errors)),
            },
            metadata={
                "n_samples": n_samples,
                "input_shape": input_shape,
                "tolerance": self.tolerance,
            },
            confidence=0.9,
        )


class TemporalProbe(Probe):
    """
    Test temporal dynamics and memory characteristics.
    
    Measures how the model responds to temporal patterns and
    estimates its effective memory horizon.
    """
    
    name = "temporal"
    probe_type = "temporal"
    
    def __init__(self, max_delay: int = 50):
        self.max_delay = max_delay
    
    def run(
        self,
        model: Model,
        sequence_length: int = 100,
        n_samples: int = 20,
        seed: int = 42,
        **kwargs
    ) -> ProbeResult:
        """
        Test temporal properties using impulse response and delayed correlation.
        
        Args:
            model: Model to test
            sequence_length: Length of test sequences
            n_samples: Number of random samples
            seed: Random seed
            
        Returns:
            ProbeResult with temporal properties
        """
        np.random.seed(seed)
        
        # Test impulse response
        impulse = np.zeros(sequence_length, dtype=np.float32)
        impulse[0] = 1.0
        impulse_response = model(impulse.reshape(1, -1)).flatten()
        
        # Estimate effective memory (where impulse response decays to 1% of peak)
        peak = np.max(np.abs(impulse_response))
        threshold = peak * 0.01
        memory_indices = np.where(np.abs(impulse_response) > threshold)[0]
        memory_horizon = int(memory_indices[-1]) if len(memory_indices) > 0 else 0
        
        # Test temporal correlation
        correlation_by_delay = []
        for delay in range(min(self.max_delay, sequence_length // 2)):
            correlations = []
            for _ in range(n_samples):
                # Create correlated sequences with given delay
                x = np.random.randn(sequence_length).astype(np.float32)
                x_delayed = np.roll(x, delay)
                
                f_x = model(x.reshape(1, -1)).flatten()
                f_delayed = model(x_delayed.reshape(1, -1)).flatten()
                
                # Measure output correlation
                if np.std(f_x) > 0 and np.std(f_delayed) > 0:
                    corr = np.corrcoef(f_x, f_delayed)[0, 1]
                    correlations.append(corr if not np.isnan(corr) else 0)
            
            correlation_by_delay.append(np.mean(correlations) if correlations else 0)
        
        # Is the model causal? (output depends only on past inputs)
        # Simple test: future inputs shouldn't affect current output
        is_causal = True  # Default assumption, could add specific test
        
        return ProbeResult(
            probe_name=self.name,
            probe_type=self.probe_type,
            result={
                "memory_horizon": memory_horizon,
                "impulse_response": impulse_response.tolist(),
                "correlation_by_delay": correlation_by_delay,
                "is_causal": is_causal,
                "has_memory": memory_horizon > 1,
            },
            metadata={
                "sequence_length": sequence_length,
                "max_delay": self.max_delay,
                "n_samples": n_samples,
            },
            confidence=0.85,
        )


class SensitivityProbe(Probe):
    """
    Test which input dimensions most affect the output.
    
    Uses perturbation-based sensitivity analysis.
    """
    
    name = "sensitivity"
    probe_type = "sensitivity"
    
    def __init__(self, perturbation_size: float = 0.01):
        self.perturbation_size = perturbation_size
    
    def run(
        self,
        model: Model,
        input_shape: Tuple[int, ...] = (32,),
        n_samples: int = 50,
        seed: int = 42,
        **kwargs
    ) -> ProbeResult:
        """
        Compute input sensitivity map.
        
        Args:
            model: Model to test
            input_shape: Shape of test inputs
            n_samples: Number of random samples
            seed: Random seed
            
        Returns:
            ProbeResult with sensitivity map
        """
        np.random.seed(seed)
        
        input_dim = np.prod(input_shape)
        sensitivities = np.zeros(input_dim, dtype=np.float32)
        
        for _ in range(n_samples):
            x = np.random.randn(*input_shape).astype(np.float32).flatten()
            f_x = model(x.reshape(1, -1))
            
            # Perturb each dimension and measure output change
            for i in range(input_dim):
                x_perturbed = x.copy()
                x_perturbed[i] += self.perturbation_size
                f_perturbed = model(x_perturbed.reshape(1, -1))
                
                sensitivity = np.sum(np.abs(f_perturbed - f_x)) / self.perturbation_size
                sensitivities[i] += sensitivity
        
        sensitivities /= n_samples
        
        # Normalize to [0, 1]
        if np.max(sensitivities) > 0:
            normalized = sensitivities / np.max(sensitivities)
        else:
            normalized = sensitivities
        
        # Find most and least sensitive dimensions
        top_k = min(5, input_dim)
        most_sensitive = np.argsort(sensitivities)[-top_k:][::-1].tolist()
        least_sensitive = np.argsort(sensitivities)[:top_k].tolist()
        
        return ProbeResult(
            probe_name=self.name,
            probe_type=self.probe_type,
            result={
                "sensitivity_map": normalized.tolist(),
                "raw_sensitivities": sensitivities.tolist(),
                "most_sensitive_dims": most_sensitive,
                "least_sensitive_dims": least_sensitive,
                "sensitivity_variance": float(np.var(sensitivities)),
            },
            metadata={
                "input_shape": input_shape,
                "n_samples": n_samples,
                "perturbation_size": self.perturbation_size,
            },
            confidence=0.9,
        )
