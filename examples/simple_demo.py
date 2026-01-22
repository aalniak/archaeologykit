"""
Example: Analyzing a simple linear model.

This demonstrates the full ArchaeologyKit pipeline on a model
that we know is linear (for validation purposes).
"""

import numpy as np

# Add parent directory to path for development
import sys
sys.path.insert(0, "..")

from archaeologykit import Model, Profiler, Decomposer, Matcher, Validator


def create_simple_lowpass_filter():
    """Create a simple moving average (low-pass) filter."""
    kernel_size = 5
    kernel = np.ones(kernel_size) / kernel_size
    
    def forward(x):
        x = x.flatten()
        # Simple convolution (moving average)
        result = np.convolve(x, kernel, mode='same')
        return result.reshape(1, -1)
    
    return forward


def create_simple_linear_model():
    """Create a simple linear transformation."""
    np.random.seed(42)
    W = np.random.randn(32, 32).astype(np.float32) * 0.1
    b = np.random.randn(32).astype(np.float32) * 0.01
    
    def forward(x):
        x = x.flatten()
        return (W @ x + b).reshape(1, -1)
    
    return forward


def create_nonlinear_model():
    """Create a simple nonlinear model (for comparison)."""
    np.random.seed(42)
    W = np.random.randn(32, 32).astype(np.float32) * 0.1
    
    def forward(x):
        x = x.flatten()
        # ReLU nonlinearity
        return np.maximum(0, W @ x).reshape(1, -1)
    
    return forward


def main():
    print("=" * 60)
    print("ArchaeologyKit Demo: Analyzing Simple Models")
    print("=" * 60)
    
    # ===============================================================
    # Example 1: Moving Average Filter
    # ===============================================================
    print("\n" + "=" * 60)
    print("Example 1: Moving Average Filter")
    print("=" * 60)
    
    # Create model
    lowpass_fn = create_simple_lowpass_filter()
    model = Model.from_callable(lowpass_fn, input_shape=(32,), output_shape=(32,))
    print(f"\nModel: {model}")
    
    # Stage 1: Behavioral Profiling
    print("\n--- Stage 1: Behavioral Profiling ---")
    profiler = Profiler(model, input_shape=(32,))
    signature = profiler.run_all_probes(verbose=True)
    
    print(f"\nBehavioral Signature: {signature}")
    print(f"  - Is linear: {signature.is_linear}")
    print(f"  - Has memory: {signature.has_memory}")
    print(f"  - Is time invariant: {signature.is_time_invariant}")
    
    # Stage 2: Structural Decomposition
    print("\n--- Stage 2: Structural Decomposition ---")
    decomposer = Decomposer(model)
    components = decomposer.extract_components(verbose=True)
    print(f"\nComponent Graph: {components}")
    
    # Stage 3: Hypothesis Matching
    print("\n--- Stage 3: Hypothesis Matching ---")
    matcher = Matcher(signature, components)
    hypotheses = matcher.find_matches(top_k=3, verbose=True)
    
    print("\nTop Hypotheses:")
    for i, h in enumerate(hypotheses, 1):
        print(f"  {i}. {h.pattern.name}: {h.similarity_score:.1%}")
        print(f"     Behavioral: {h.behavioral_match:.1%}, Structural: {h.structural_match:.1%}")
    
    # Stage 4: Validation
    print("\n--- Stage 4: Validation ---")
    if hypotheses:
        validator = Validator(model, hypotheses[0])
        report = validator.validate(verbose=True)
        print(f"\nValidation Report:\n{report}")
    
    # ===============================================================
    # Example 2: Linear Model vs Nonlinear Model
    # ===============================================================
    print("\n" + "=" * 60)
    print("Example 2: Linear vs Nonlinear Model Comparison")
    print("=" * 60)
    
    # Linear model
    print("\n--- Linear Model ---")
    linear_fn = create_simple_linear_model()
    linear_model = Model.from_callable(linear_fn, input_shape=(32,))
    
    profiler = Profiler(linear_model, input_shape=(32,))
    linear_sig = profiler.run_all_probes()
    print(f"Linear model - Is linear: {linear_sig.is_linear}")
    
    # Nonlinear model
    print("\n--- Nonlinear Model ---")
    nonlinear_fn = create_nonlinear_model()
    nonlinear_model = Model.from_callable(nonlinear_fn, input_shape=(32,))
    
    profiler = Profiler(nonlinear_model, input_shape=(32,))
    nonlinear_sig = profiler.run_all_probes()
    print(f"Nonlinear model - Is linear: {nonlinear_sig.is_linear}")
    
    # Compare hypotheses
    print("\n--- Hypothesis Comparison ---")
    
    linear_matcher = Matcher(linear_sig)
    linear_hyps = linear_matcher.find_matches(top_k=3)
    print("\nLinear model top matches:")
    for h in linear_hyps:
        print(f"  - {h.pattern.name}: {h.similarity_score:.1%}")
    
    nonlinear_matcher = Matcher(nonlinear_sig)
    nonlinear_hyps = nonlinear_matcher.find_matches(top_k=3)
    print("\nNonlinear model top matches:")
    for h in nonlinear_hyps:
        print(f"  - {h.pattern.name}: {h.similarity_score:.1%}")
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
