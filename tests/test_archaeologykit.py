"""
Tests for the ArchaeologyKit framework.
"""

import numpy as np
import pytest

from archaeologykit import Model, Profiler, Decomposer, Matcher, Validator


class TestModel:
    """Tests for the Model wrapper."""
    
    def test_from_callable(self):
        """Test creating a model from a callable."""
        def identity(x):
            return x
        
        model = Model.from_callable(identity)
        x = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(model(x), x)
    
    def test_linear_model(self):
        """Test with a linear transformation."""
        W = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        
        def linear(x):
            return x.reshape(-1) @ W
        
        model = Model.from_callable(linear, input_shape=(3,), output_shape=(2,))
        
        x = np.array([1.0, 2.0, 3.0], dtype=np.float32).reshape(1, -1)
        output = model(x)
        expected = np.array([4.0, 5.0])
        
        np.testing.assert_array_almost_equal(output.flatten(), expected)


class TestProfiler:
    """Tests for the Profiler and probes."""
    
    @pytest.fixture
    def linear_model(self):
        """Create a simple linear model."""
        W = np.eye(32, dtype=np.float32)
        
        def forward(x):
            return (x.flatten() @ W).reshape(1, -1)
        
        return Model.from_callable(forward, input_shape=(32,))
    
    @pytest.fixture
    def nonlinear_model(self):
        """Create a simple nonlinear model."""
        W = np.eye(32, dtype=np.float32)
        
        def forward(x):
            return np.maximum(0, x.flatten() @ W).reshape(1, -1)  # ReLU
        
        return Model.from_callable(forward, input_shape=(32,))
    
    def test_linearity_probe_linear(self, linear_model):
        """Test that linearity probe detects linear models."""
        profiler = Profiler(linear_model)
        signature = profiler.run_all_probes()
        
        assert signature.is_linear == True
    
    def test_linearity_probe_nonlinear(self, nonlinear_model):
        """Test that linearity probe detects nonlinear models."""
        profiler = Profiler(nonlinear_model)
        signature = profiler.run_all_probes()
        
        assert signature.is_linear == False
    
    def test_quick_profile(self, linear_model):
        """Test quick profiling mode."""
        profiler = Profiler(linear_model)
        signature = profiler.run_quick_profile()
        
        assert len(signature.probe_results) > 0


class TestDecomposer:
    """Tests for the Decomposer."""
    
    def test_generic_decomposition(self):
        """Test decomposition of a generic model."""
        def identity(x):
            return x
        
        model = Model.from_callable(identity)
        decomposer = Decomposer(model)
        components = decomposer.extract_components()
        
        assert len(components.nodes) >= 1


class TestMatcher:
    """Tests for the Matcher."""
    
    def test_pattern_library(self):
        """Test that pattern library loads."""
        from archaeologykit.matcher import PatternLibrary
        
        library = PatternLibrary()
        assert len(library) > 0
        
        # Check some expected patterns
        assert library.get_pattern("kalman_filter") is not None
        assert library.get_pattern("lowpass_filter") is not None
    
    def test_matching_linear_model(self):
        """Test matching on a linear model."""
        from archaeologykit.profiler.signature import BehavioralSignature, ProbeResult
        
        # Create a signature that looks like a linear filter
        signature = BehavioralSignature()
        signature.add_result(ProbeResult(
            probe_name="linearity",
            probe_type="mathematical",
            result={"linearity_score": 0.99, "is_linear": True},
        ))
        signature.add_result(ProbeResult(
            probe_name="frequency_response",
            probe_type="signal",
            result={"is_lowpass": True, "is_highpass": False},
        ))
        
        matcher = Matcher(signature)
        hypotheses = matcher.find_matches(top_k=5)
        
        assert len(hypotheses) > 0
        # Lowpass filter should be a good match
        pattern_names = [h.pattern.name for h in hypotheses]
        assert "lowpass_filter" in pattern_names


class TestValidator:
    """Tests for the Validator."""
    
    def test_validation_report(self):
        """Test that validation produces a report."""
        from archaeologykit.matcher import MatchResult, AlgorithmPattern
        
        # Create a simple model
        def identity(x):
            return x
        
        model = Model.from_callable(identity, input_shape=(32,))
        
        # Create a dummy hypothesis
        pattern = AlgorithmPattern(name="test", category="test")
        hypothesis = MatchResult(
            pattern=pattern,
            similarity_score=0.5,
            behavioral_match=0.5,
            structural_match=0.5,
        )
        
        validator = Validator(model, hypothesis)
        report = validator.validate(n_samples=10)
        
        assert report.overall_confidence >= 0
        assert len(report.tests) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
