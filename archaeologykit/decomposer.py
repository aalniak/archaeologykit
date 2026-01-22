"""
Stage 2: Structural Decomposition

Analyze the model's internal structure to identify functional components.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .model import Model


class ComponentNode:
    """Represents a functional component in the model."""
    
    def __init__(
        self,
        name: str,
        component_type: str,
        layer_indices: List[int] = None,
        hypothesized_role: str = "",
        metadata: Dict[str, Any] = None,
    ):
        self.name = name
        self.component_type = component_type
        self.layer_indices = layer_indices or []
        self.hypothesized_role = hypothesized_role
        self.metadata = metadata or {}
        
    def __repr__(self) -> str:
        return f"ComponentNode({self.name}: {self.component_type})"


class ComponentGraph:
    """
    Graph of functional components and their connections.
    
    Represents the structural decomposition of a model.
    """
    
    def __init__(self):
        self.nodes: Dict[str, ComponentNode] = {}
        self.edges: List[Tuple[str, str, Dict[str, Any]]] = []
        self.metadata: Dict[str, Any] = {}
    
    def add_node(self, node: ComponentNode) -> None:
        """Add a component node to the graph."""
        self.nodes[node.name] = node
    
    def add_edge(
        self,
        source: str,
        target: str,
        metadata: Dict[str, Any] = None
    ) -> None:
        """Add a directed edge between components."""
        self.edges.append((source, target, metadata or {}))
    
    def get_node(self, name: str) -> Optional[ComponentNode]:
        """Get a component by name."""
        return self.nodes.get(name)
    
    def get_downstream(self, name: str) -> List[str]:
        """Get all components that receive input from the given component."""
        return [target for source, target, _ in self.edges if source == name]
    
    def get_upstream(self, name: str) -> List[str]:
        """Get all components that provide input to the given component."""
        return [source for source, target, _ in self.edges if target == name]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "nodes": {
                name: {
                    "type": node.component_type,
                    "role": node.hypothesized_role,
                    "layers": node.layer_indices,
                    "metadata": node.metadata,
                }
                for name, node in self.nodes.items()
            },
            "edges": [
                {"source": s, "target": t, "metadata": m}
                for s, t, m in self.edges
            ],
            "metadata": self.metadata,
        }
    
    def __repr__(self) -> str:
        return f"ComponentGraph(nodes={len(self.nodes)}, edges={len(self.edges)})"


class Decomposer:
    """
    Analyzes model structure to identify functional components.
    
    Stage 2 of the Algorithmic Archaeology framework.
    
    Example:
        >>> decomposer = Decomposer(model)
        >>> components = decomposer.extract_components()
        >>> print(components)
    """
    
    def __init__(self, model: Model):
        """
        Initialize the decomposer.
        
        Args:
            model: The model to decompose
        """
        self.model = model
        self._graph: Optional[ComponentGraph] = None
    
    def extract_components(self, verbose: bool = False) -> ComponentGraph:
        """
        Extract functional components from the model.
        
        Args:
            verbose: If True, print progress
            
        Returns:
            ComponentGraph representing the model's structure
        """
        self._graph = ComponentGraph()
        
        # Analyze based on framework
        if self.model.framework == "pytorch":
            self._analyze_pytorch(verbose)
        elif self.model.framework == "tensorflow":
            self._analyze_tensorflow(verbose)
        else:
            self._analyze_generic(verbose)
        
        # Run structural analyses
        self._analyze_weights(verbose)
        self._identify_patterns(verbose)
        
        return self._graph
    
    def _analyze_pytorch(self, verbose: bool = False) -> None:
        """Analyze PyTorch model structure."""
        layers = self.model.get_layers()
        if not layers:
            return
        
        for i, layer_info in enumerate(layers):
            name = layer_info["name"]
            layer_type = layer_info["type"]
            
            # Categorize the layer
            if "Linear" in layer_type or "Dense" in layer_type:
                component_type = "linear_transform"
            elif "Conv" in layer_type:
                component_type = "convolution"
            elif "RNN" in layer_type or "LSTM" in layer_type or "GRU" in layer_type:
                component_type = "recurrent"
            elif "Attention" in layer_type:
                component_type = "attention"
            elif "Norm" in layer_type:
                component_type = "normalization"
            elif "Dropout" in layer_type:
                component_type = "regularization"
            elif "ReLU" in layer_type or "Sigmoid" in layer_type or "Tanh" in layer_type:
                component_type = "activation"
            else:
                component_type = "other"
            
            node = ComponentNode(
                name=name,
                component_type=component_type,
                layer_indices=[i],
                metadata={"original_type": layer_type},
            )
            self._graph.add_node(node)
            
            # Add sequential edges (simplified - assumes sequential model)
            if i > 0:
                prev_name = layers[i - 1]["name"]
                self._graph.add_edge(prev_name, name)
            
            if verbose:
                print(f"  Found component: {name} ({component_type})")
    
    def _analyze_tensorflow(self, verbose: bool = False) -> None:
        """Analyze TensorFlow model structure."""
        layers = self.model.get_layers()
        if not layers:
            return
        
        for i, layer_info in enumerate(layers):
            name = layer_info["name"]
            layer_type = layer_info["type"]
            
            # Similar categorization as PyTorch
            component_type = "other"
            if "Dense" in layer_type:
                component_type = "linear_transform"
            elif "Conv" in layer_type:
                component_type = "convolution"
            elif "LSTM" in layer_type or "GRU" in layer_type or "RNN" in layer_type:
                component_type = "recurrent"
            elif "Attention" in layer_type:
                component_type = "attention"
            
            node = ComponentNode(
                name=name,
                component_type=component_type,
                layer_indices=[i],
                metadata={"original_type": layer_type},
            )
            self._graph.add_node(node)
            
            if verbose:
                print(f"  Found component: {name} ({component_type})")
    
    def _analyze_generic(self, verbose: bool = False) -> None:
        """Generic analysis for unknown frameworks."""
        # Create a single "black_box" component
        node = ComponentNode(
            name="model",
            component_type="black_box",
            hypothesized_role="unknown",
        )
        self._graph.add_node(node)
        
        if verbose:
            print("  Model structure not accessible - treating as black box")
    
    def _analyze_weights(self, verbose: bool = False) -> None:
        """Analyze weight patterns in the model."""
        params = self.model.get_parameters()
        if not params:
            return
        
        weight_analysis = {}
        
        for name, weights in params.items():
            if len(weights.shape) < 2:
                continue
            
            analysis = {
                "shape": weights.shape,
                "sparsity": float(np.mean(np.abs(weights) < 1e-6)),
                "rank_estimate": self._estimate_rank(weights),
                "symmetry_score": self._check_symmetry(weights),
            }
            weight_analysis[name] = analysis
            
            if verbose:
                print(f"  Weight analysis for {name}: rank≈{analysis['rank_estimate']}, sparsity={analysis['sparsity']:.2%}")
        
        self._graph.metadata["weight_analysis"] = weight_analysis
    
    def _estimate_rank(self, weights: np.ndarray) -> int:
        """Estimate effective rank of weight matrix."""
        if len(weights.shape) != 2:
            weights = weights.reshape(weights.shape[0], -1)
        
        try:
            s = np.linalg.svd(weights, compute_uv=False)
            # Effective rank: number of singular values > 1% of max
            threshold = 0.01 * s[0]
            return int(np.sum(s > threshold))
        except:
            return min(weights.shape)
    
    def _check_symmetry(self, weights: np.ndarray) -> float:
        """Check if weight matrix has structural symmetry."""
        if len(weights.shape) != 2 or weights.shape[0] != weights.shape[1]:
            return 0.0
        
        # Check for symmetric matrix
        diff = np.abs(weights - weights.T)
        symmetry_score = 1.0 - np.mean(diff) / (np.mean(np.abs(weights)) + 1e-8)
        return float(max(0, symmetry_score))
    
    def _identify_patterns(self, verbose: bool = False) -> None:
        """Identify common structural patterns."""
        patterns_found = []
        
        # Check for bottleneck pattern (expansion -> compression)
        # Check for residual connections
        # Check for attention patterns
        
        # For now, just record basic structure
        node_types = [node.component_type for node in self._graph.nodes.values()]
        
        if "recurrent" in node_types:
            patterns_found.append("sequential_processing")
        if "attention" in node_types:
            patterns_found.append("attention_mechanism")
        if node_types.count("linear_transform") >= 3:
            patterns_found.append("deep_feedforward")
        
        self._graph.metadata["patterns"] = patterns_found
        
        if verbose and patterns_found:
            print(f"  Patterns identified: {patterns_found}")
    
    @property
    def graph(self) -> Optional[ComponentGraph]:
        """Get the most recent component graph."""
        return self._graph
    
    def __repr__(self) -> str:
        return f"Decomposer(model={self.model.framework})"
