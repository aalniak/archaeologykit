"""
Stage 3: Hypothesis Matching

Match observed behavior and structure against known algorithmic patterns.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .profiler.signature import BehavioralSignature
from .decomposer import ComponentGraph


@dataclass
class AlgorithmPattern:
    """
    A pattern representing a known algorithm.
    
    Used for matching against observed model behavior.
    """
    name: str
    category: str
    
    # Behavioral expectations
    behavioral_fingerprint: Dict[str, Any] = field(default_factory=dict)
    
    # Structural expectations
    structural_signature: Dict[str, Any] = field(default_factory=dict)
    
    # Additional metadata
    description: str = ""
    references: List[str] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return f"AlgorithmPattern({self.name})"


@dataclass
class MatchResult:
    """Result of matching a model against an algorithm pattern."""
    pattern: AlgorithmPattern
    similarity_score: float
    behavioral_match: float
    structural_match: float
    evidence: Dict[str, Any] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        return f"MatchResult({self.pattern.name}: {self.similarity_score:.2%})"


class PatternLibrary:
    """
    Library of known algorithmic patterns.
    
    Extensible collection of patterns that models can be matched against.
    """
    
    def __init__(self):
        self._patterns: Dict[str, AlgorithmPattern] = {}
        self._load_default_patterns()
    
    def _load_default_patterns(self) -> None:
        """Load built-in patterns."""
        
        # Kalman Filter pattern
        self.add_pattern(AlgorithmPattern(
            name="kalman_filter",
            category="filtering/estimation",
            behavioral_fingerprint={
                "linearity": True,
                "has_memory": True,
                "temporal_dynamics": "recursive",
                "noise_response": "optimal_gaussian",
            },
            structural_signature={
                "components": ["prediction", "gain", "update"],
                "pattern": "recursive_estimation",
            },
            description="Optimal linear state estimator for Gaussian noise",
        ))
        
        # Low-pass filter pattern
        self.add_pattern(AlgorithmPattern(
            name="lowpass_filter",
            category="filtering",
            behavioral_fingerprint={
                "linearity": True,
                "is_lowpass": True,
                "has_memory": True,
            },
            structural_signature={
                "pattern": "convolution",
            },
            description="Attenuates high-frequency components",
        ))
        
        # High-pass filter pattern
        self.add_pattern(AlgorithmPattern(
            name="highpass_filter",
            category="filtering",
            behavioral_fingerprint={
                "linearity": True,
                "is_highpass": True,
                "has_memory": True,
            },
            structural_signature={
                "pattern": "convolution",
            },
            description="Attenuates low-frequency components",
        ))
        
        # Moving average pattern
        self.add_pattern(AlgorithmPattern(
            name="moving_average",
            category="filtering",
            behavioral_fingerprint={
                "linearity": True,
                "is_lowpass": True,
                "shift_invariant": True,
            },
            structural_signature={
                "pattern": "convolution",
                "weights": "uniform",
            },
            description="Simple smoothing by averaging over a window",
        ))
        
        # Sorting pattern
        self.add_pattern(AlgorithmPattern(
            name="sorting",
            category="ordering",
            behavioral_fingerprint={
                "linearity": False,
                "permutation_invariant": False,  # Output depends on relative order
            },
            structural_signature={
                "components": ["comparators", "swaps"],
                "pattern": "comparison_network",
            },
            description="Orders elements according to some criterion",
        ))
        
        # PID Controller pattern
        self.add_pattern(AlgorithmPattern(
            name="pid_controller",
            category="control",
            behavioral_fingerprint={
                "linearity": True,
                "has_memory": True,
                "components": ["proportional", "integral", "derivative"],
            },
            structural_signature={
                "pattern": "parallel_sum",
            },
            description="Proportional-Integral-Derivative control",
        ))
        
        # Linear regression pattern
        self.add_pattern(AlgorithmPattern(
            name="linear_regression",
            category="estimation",
            behavioral_fingerprint={
                "linearity": True,
                "has_memory": False,
            },
            structural_signature={
                "pattern": "single_linear_layer",
            },
            description="Linear mapping from inputs to outputs",
        ))
        
        # Softmax / attention pattern
        self.add_pattern(AlgorithmPattern(
            name="softmax_attention",
            category="selection",
            behavioral_fingerprint={
                "linearity": False,
                "output_sums_to_one": True,
            },
            structural_signature={
                "components": ["query", "key", "value", "softmax"],
                "pattern": "attention_mechanism",
            },
            description="Soft selection via normalized exponentials",
        ))
        
        # Gradient descent pattern
        self.add_pattern(AlgorithmPattern(
            name="gradient_descent",
            category="optimization",
            behavioral_fingerprint={
                "iterative": True,
                "converges": True,
            },
            structural_signature={
                "components": ["gradient", "update", "step_size"],
                "pattern": "iterative_update",
            },
            description="Iterative optimization via gradient following",
        ))
    
    def add_pattern(self, pattern: AlgorithmPattern) -> None:
        """Add a pattern to the library."""
        self._patterns[pattern.name] = pattern
    
    def get_pattern(self, name: str) -> Optional[AlgorithmPattern]:
        """Get a pattern by name."""
        return self._patterns.get(name)
    
    def get_patterns_by_category(self, category: str) -> List[AlgorithmPattern]:
        """Get all patterns in a category."""
        return [p for p in self._patterns.values() if p.category.startswith(category)]
    
    def all_patterns(self) -> List[AlgorithmPattern]:
        """Get all patterns in the library."""
        return list(self._patterns.values())
    
    def __len__(self) -> int:
        return len(self._patterns)
    
    def __repr__(self) -> str:
        return f"PatternLibrary(patterns={len(self._patterns)})"


class Matcher:
    """
    Matches model behavior and structure against known patterns.
    
    Stage 3 of the Algorithmic Archaeology framework.
    
    Example:
        >>> matcher = Matcher(behavioral_signature, component_graph)
        >>> hypotheses = matcher.find_matches(top_k=5)
    """
    
    def __init__(
        self,
        signature: BehavioralSignature,
        components: Optional[ComponentGraph] = None,
        library: Optional[PatternLibrary] = None,
    ):
        """
        Initialize the matcher.
        
        Args:
            signature: Behavioral signature from Stage 1
            components: Component graph from Stage 2 (optional)
            library: Pattern library to match against (uses default if not provided)
        """
        self.signature = signature
        self.components = components
        self.library = library or PatternLibrary()
        self._results: List[MatchResult] = []
    
    def find_matches(
        self,
        top_k: int = 5,
        category_filter: Optional[str] = None,
        verbose: bool = False,
    ) -> List[MatchResult]:
        """
        Find the best matching algorithm patterns.
        
        Args:
            top_k: Number of top matches to return
            category_filter: Only match patterns in this category
            verbose: If True, print progress
            
        Returns:
            List of MatchResult sorted by similarity score
        """
        self._results = []
        
        patterns = self.library.all_patterns()
        if category_filter:
            patterns = self.library.get_patterns_by_category(category_filter)
        
        for pattern in patterns:
            if verbose:
                print(f"Matching against {pattern.name}...")
            
            result = self._match_pattern(pattern)
            self._results.append(result)
            
            if verbose:
                print(f"  Score: {result.similarity_score:.2%}")
        
        # Sort by similarity score
        self._results.sort(key=lambda r: r.similarity_score, reverse=True)
        
        return self._results[:top_k]
    
    def _match_pattern(self, pattern: AlgorithmPattern) -> MatchResult:
        """
        Match a single pattern against the model.
        
        Args:
            pattern: The pattern to match
            
        Returns:
            MatchResult with scores and evidence
        """
        behavioral_score = self._compute_behavioral_match(pattern)
        structural_score = self._compute_structural_match(pattern)
        
        # Combined score (weighted average)
        combined = 0.6 * behavioral_score + 0.4 * structural_score
        
        return MatchResult(
            pattern=pattern,
            similarity_score=combined,
            behavioral_match=behavioral_score,
            structural_match=structural_score,
            evidence=self._gather_evidence(pattern),
        )
    
    def _compute_behavioral_match(self, pattern: AlgorithmPattern) -> float:
        """Compute behavioral match score."""
        fingerprint = pattern.behavioral_fingerprint
        if not fingerprint:
            return 0.5  # No behavioral expectation, neutral score
        
        matches = 0
        total = 0
        
        # Check linearity
        if "linearity" in fingerprint:
            total += 1
            expected = fingerprint["linearity"]
            actual = self.signature.is_linear
            if actual is not None and actual == expected:
                matches += 1
        
        # Check memory
        if "has_memory" in fingerprint:
            total += 1
            expected = fingerprint["has_memory"]
            actual = self.signature.has_memory
            if actual is not None and actual == expected:
                matches += 1
        
        # Check frequency response characteristics
        freq_result = self.signature.get_result("frequency_response")
        if freq_result and "is_lowpass" in fingerprint:
            total += 1
            if freq_result.result.get("is_lowpass") == fingerprint["is_lowpass"]:
                matches += 1
        
        if freq_result and "is_highpass" in fingerprint:
            total += 1
            if freq_result.result.get("is_highpass") == fingerprint["is_highpass"]:
                matches += 1
        
        # Check invariances
        inv_result = self.signature.get_result("invariance")
        if inv_result and "shift_invariant" in fingerprint:
            total += 1
            if inv_result.result.get("shift_invariant") == fingerprint["shift_invariant"]:
                matches += 1
        
        if inv_result and "permutation_invariant" in fingerprint:
            total += 1
            if inv_result.result.get("permutation_invariant") == fingerprint["permutation_invariant"]:
                matches += 1
        
        return matches / total if total > 0 else 0.5
    
    def _compute_structural_match(self, pattern: AlgorithmPattern) -> float:
        """Compute structural match score."""
        if self.components is None:
            return 0.5  # No structural info, neutral score
        
        signature = pattern.structural_signature
        if not signature:
            return 0.5
        
        matches = 0
        total = 0
        
        # Check for expected component types
        if "components" in signature:
            expected_components = set(signature["components"])
            actual_types = {node.component_type for node in self.components.nodes.values()}
            
            for comp in expected_components:
                total += 1
                if any(comp in t for t in actual_types):
                    matches += 1
        
        # Check for expected patterns
        if "pattern" in signature:
            total += 1
            expected_pattern = signature["pattern"]
            actual_patterns = self.components.metadata.get("patterns", [])
            if expected_pattern in actual_patterns:
                matches += 1
        
        return matches / total if total > 0 else 0.5
    
    def _gather_evidence(self, pattern: AlgorithmPattern) -> Dict[str, Any]:
        """Gather evidence supporting or refuting the match."""
        evidence = {
            "supporting": [],
            "refuting": [],
        }
        
        # Linearity evidence
        if self.signature.is_linear is not None:
            if pattern.behavioral_fingerprint.get("linearity") == self.signature.is_linear:
                evidence["supporting"].append(
                    f"Linearity matches: expected={pattern.behavioral_fingerprint.get('linearity')}, "
                    f"observed={self.signature.is_linear}"
                )
            elif "linearity" in pattern.behavioral_fingerprint:
                evidence["refuting"].append(
                    f"Linearity mismatch: expected={pattern.behavioral_fingerprint.get('linearity')}, "
                    f"observed={self.signature.is_linear}"
                )
        
        # Memory evidence
        if self.signature.has_memory is not None:
            if pattern.behavioral_fingerprint.get("has_memory") == self.signature.has_memory:
                evidence["supporting"].append(
                    f"Memory matches: expected={pattern.behavioral_fingerprint.get('has_memory')}, "
                    f"observed={self.signature.has_memory}"
                )
            elif "has_memory" in pattern.behavioral_fingerprint:
                evidence["refuting"].append(
                    f"Memory mismatch: expected={pattern.behavioral_fingerprint.get('has_memory')}, "
                    f"observed={self.signature.has_memory}"
                )
        
        return evidence
    
    @property
    def results(self) -> List[MatchResult]:
        """Get all match results."""
        return self._results.copy()
    
    def __repr__(self) -> str:
        return f"Matcher(patterns={len(self.library)}, results={len(self._results)})"
