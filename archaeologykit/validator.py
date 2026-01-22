"""
Stage 4: Validation

Validate hypotheses through substitution, ablation, and predictive testing.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .model import Model
from .matcher import AlgorithmPattern, MatchResult


@dataclass
class ValidationTest:
    """Result of a single validation test."""
    name: str
    test_type: str
    passed: bool
    score: float
    details: Dict[str, Any] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        status = "✓" if self.passed else "✗"
        return f"ValidationTest({status} {self.name}: {self.score:.2%})"


@dataclass 
class ValidationReport:
    """
    Complete validation report for a hypothesis.
    
    The output of Stage 4 - proof that the model implements
    the hypothesized algorithm.
    """
    hypothesis: AlgorithmPattern
    overall_confidence: float
    tests: List[ValidationTest] = field(default_factory=list)
    substitution_fidelity: Optional[float] = None
    ablation_results: Dict[str, Any] = field(default_factory=dict)
    deviations: List[str] = field(default_factory=list)
    
    def add_test(self, test: ValidationTest) -> None:
        """Add a test result."""
        self.tests.append(test)
    
    @property
    def all_tests_passed(self) -> bool:
        """Check if all tests passed."""
        return all(t.passed for t in self.tests)
    
    @property
    def pass_rate(self) -> float:
        """Fraction of tests that passed."""
        if not self.tests:
            return 0.0
        return sum(1 for t in self.tests if t.passed) / len(self.tests)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "hypothesis": self.hypothesis.name,
            "overall_confidence": self.overall_confidence,
            "pass_rate": self.pass_rate,
            "tests": [
                {
                    "name": t.name,
                    "type": t.test_type,
                    "passed": t.passed,
                    "score": t.score,
                    "details": t.details,
                }
                for t in self.tests
            ],
            "substitution_fidelity": self.substitution_fidelity,
            "deviations": self.deviations,
        }
    
    def __repr__(self) -> str:
        return (
            f"ValidationReport(\n"
            f"  hypothesis={self.hypothesis.name},\n"
            f"  confidence={self.overall_confidence:.1%},\n"
            f"  tests={len(self.tests)},\n"
            f"  pass_rate={self.pass_rate:.1%}\n"
            f")"
        )


class Validator:
    """
    Validates hypotheses about what algorithm a model implements.
    
    Stage 4 of the Algorithmic Archaeology framework.
    
    Example:
        >>> validator = Validator(model, hypothesis)
        >>> report = validator.validate()
        >>> print(report.overall_confidence)
    """
    
    def __init__(
        self,
        model: Model,
        hypothesis: MatchResult,
        classical_impl: Optional[Callable] = None,
    ):
        """
        Initialize the validator.
        
        Args:
            model: The model to validate
            hypothesis: The algorithm hypothesis to test
            classical_impl: Optional classical implementation for comparison
        """
        self.model = model
        self.hypothesis = hypothesis
        self.classical_impl = classical_impl
        self._report: Optional[ValidationReport] = None
    
    def validate(
        self,
        n_samples: int = 100,
        input_shape: Tuple[int, ...] = (32,),
        verbose: bool = False,
    ) -> ValidationReport:
        """
        Run full validation suite.
        
        Args:
            n_samples: Number of test samples
            input_shape: Shape of test inputs
            verbose: If True, print progress
            
        Returns:
            ValidationReport with all test results
        """
        self._report = ValidationReport(
            hypothesis=self.hypothesis.pattern,
            overall_confidence=0.0,
        )
        
        # Run substitution test if classical implementation provided
        if self.classical_impl is not None:
            if verbose:
                print("Running substitution test...")
            self._substitution_test(n_samples, input_shape)
        
        # Run behavioral consistency tests
        if verbose:
            print("Running behavioral consistency tests...")
        self._behavioral_consistency_test(n_samples, input_shape)
        
        # Run edge case tests
        if verbose:
            print("Running edge case tests...")
        self._edge_case_test(input_shape)
        
        # Run perturbation tests
        if verbose:
            print("Running perturbation robustness tests...")
        self._perturbation_test(n_samples, input_shape)
        
        # Compute overall confidence
        self._compute_confidence()
        
        if verbose:
            print(f"\nValidation complete: {self._report.overall_confidence:.1%} confidence")
        
        return self._report
    
    def _substitution_test(
        self,
        n_samples: int,
        input_shape: Tuple[int, ...],
    ) -> None:
        """Test by comparing neural model to classical implementation."""
        np.random.seed(42)
        
        errors = []
        for _ in range(n_samples):
            x = np.random.randn(*input_shape).astype(np.float32)
            
            neural_output = self.model(x.reshape(1, -1)).flatten()
            classical_output = np.array(self.classical_impl(x)).flatten()
            
            # Normalize for comparison
            if np.std(neural_output) > 0 and np.std(classical_output) > 0:
                neural_norm = (neural_output - np.mean(neural_output)) / np.std(neural_output)
                classical_norm = (classical_output - np.mean(classical_output)) / np.std(classical_output)
                error = np.mean(np.abs(neural_norm - classical_norm))
            else:
                error = np.mean(np.abs(neural_output - classical_output))
            
            errors.append(error)
        
        mean_error = np.mean(errors)
        fidelity = np.exp(-mean_error)  # Convert error to similarity
        
        self._report.substitution_fidelity = fidelity
        
        self._report.add_test(ValidationTest(
            name="substitution_fidelity",
            test_type="substitution",
            passed=fidelity > 0.8,
            score=fidelity,
            details={
                "mean_error": float(mean_error),
                "std_error": float(np.std(errors)),
            },
        ))
    
    def _behavioral_consistency_test(
        self,
        n_samples: int,
        input_shape: Tuple[int, ...],
    ) -> None:
        """Test behavioral consistency with expected algorithm properties."""
        pattern = self.hypothesis.pattern
        fingerprint = pattern.behavioral_fingerprint
        
        np.random.seed(42)
        
        # Test linearity consistency if expected
        if fingerprint.get("linearity", False):
            errors = []
            for _ in range(n_samples // 2):
                x = np.random.randn(*input_shape).astype(np.float32)
                y = np.random.randn(*input_shape).astype(np.float32)
                alpha, beta = np.random.uniform(-1, 1, 2)
                
                f_x = self.model(x.reshape(1, -1))
                f_y = self.model(y.reshape(1, -1))
                f_combined = self.model((alpha * x + beta * y).reshape(1, -1))
                
                expected = alpha * f_x + beta * f_y
                errors.append(np.mean(np.abs(f_combined - expected)))
            
            linearity_score = np.exp(-np.mean(errors))
            self._report.add_test(ValidationTest(
                name="linearity_consistency",
                test_type="behavioral",
                passed=linearity_score > 0.8,
                score=linearity_score,
                details={"mean_error": float(np.mean(errors))},
            ))
        
        # Test temporal consistency if has_memory expected
        if fingerprint.get("has_memory", False):
            # Check that outputs depend on input history
            sequence_length = input_shape[0]
            
            x = np.random.randn(sequence_length).astype(np.float32)
            f_x = self.model(x.reshape(1, -1))
            
            # Modify early part of sequence
            x_modified = x.copy()
            x_modified[:sequence_length // 4] += 0.5
            f_modified = self.model(x_modified.reshape(1, -1))
            
            # Output should change
            has_memory = np.mean(np.abs(f_x - f_modified)) > 0.01
            
            self._report.add_test(ValidationTest(
                name="memory_dependency",
                test_type="behavioral",
                passed=has_memory,
                score=1.0 if has_memory else 0.0,
                details={"output_difference": float(np.mean(np.abs(f_x - f_modified)))},
            ))
    
    def _edge_case_test(self, input_shape: Tuple[int, ...]) -> None:
        """Test behavior on edge cases."""
        # Zero input
        zero_input = np.zeros(input_shape, dtype=np.float32)
        zero_output = self.model(zero_input.reshape(1, -1))
        
        zero_test = np.allclose(zero_output, 0) or np.all(np.isfinite(zero_output))
        
        self._report.add_test(ValidationTest(
            name="zero_input_stability",
            test_type="edge_case",
            passed=zero_test,
            score=1.0 if zero_test else 0.0,
            details={"output_norm": float(np.linalg.norm(zero_output))},
        ))
        
        # Large input
        large_input = np.ones(input_shape, dtype=np.float32) * 100
        large_output = self.model(large_input.reshape(1, -1))
        
        large_test = np.all(np.isfinite(large_output))
        
        self._report.add_test(ValidationTest(
            name="large_input_stability",
            test_type="edge_case",
            passed=large_test,
            score=1.0 if large_test else 0.0,
            details={"output_finite": large_test},
        ))
        
        # Constant input
        constant_input = np.ones(input_shape, dtype=np.float32)
        constant_output = self.model(constant_input.reshape(1, -1))
        
        constant_test = np.all(np.isfinite(constant_output))
        
        self._report.add_test(ValidationTest(
            name="constant_input_stability",
            test_type="edge_case",
            passed=constant_test,
            score=1.0 if constant_test else 0.0,
        ))
    
    def _perturbation_test(
        self,
        n_samples: int,
        input_shape: Tuple[int, ...],
    ) -> None:
        """Test robustness to small perturbations."""
        np.random.seed(42)
        
        perturbation_sizes = [0.001, 0.01, 0.1]
        results = {}
        
        for eps in perturbation_sizes:
            sensitivities = []
            
            for _ in range(n_samples):
                x = np.random.randn(*input_shape).astype(np.float32)
                perturbation = np.random.randn(*input_shape).astype(np.float32) * eps
                
                f_x = self.model(x.reshape(1, -1))
                f_perturbed = self.model((x + perturbation).reshape(1, -1))
                
                output_change = np.linalg.norm(f_perturbed - f_x)
                input_change = np.linalg.norm(perturbation)
                
                if input_change > 0:
                    sensitivity = output_change / input_change
                    sensitivities.append(sensitivity)
            
            results[f"eps_{eps}"] = {
                "mean_sensitivity": float(np.mean(sensitivities)),
                "std_sensitivity": float(np.std(sensitivities)),
            }
        
        # Model should be reasonably smooth (sensitivity bounded)
        mean_sensitivity = np.mean([r["mean_sensitivity"] for r in results.values()])
        is_smooth = mean_sensitivity < 100  # Reasonable upper bound
        
        self._report.add_test(ValidationTest(
            name="perturbation_smoothness",
            test_type="robustness",
            passed=is_smooth,
            score=np.exp(-mean_sensitivity / 100),
            details=results,
        ))
    
    def _compute_confidence(self) -> None:
        """Compute overall validation confidence."""
        if not self._report.tests:
            self._report.overall_confidence = 0.0
            return
        
        # Weight different test types
        weights = {
            "substitution": 2.0,
            "behavioral": 1.5,
            "edge_case": 1.0,
            "robustness": 1.0,
        }
        
        weighted_sum = 0.0
        weight_total = 0.0
        
        for test in self._report.tests:
            w = weights.get(test.test_type, 1.0)
            weighted_sum += test.score * w
            weight_total += w
        
        self._report.overall_confidence = weighted_sum / weight_total if weight_total > 0 else 0.0
        
        # Record any significant deviations
        for test in self._report.tests:
            if not test.passed:
                self._report.deviations.append(f"{test.name}: score={test.score:.2%}")
    
    @property
    def report(self) -> Optional[ValidationReport]:
        """Get the most recent validation report."""
        return self._report
    
    def __repr__(self) -> str:
        return f"Validator(hypothesis={self.hypothesis.pattern.name})"
