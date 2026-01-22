"""
Model wrapper that provides a unified interface for different ML frameworks.
"""

from typing import Any, Callable, Optional, Union
import numpy as np


class Model:
    """
    Unified wrapper for neural network models from various frameworks.
    
    Provides a consistent interface for probing and analyzing models
    regardless of whether they're from PyTorch, TensorFlow, JAX, or raw NumPy.
    
    Example:
        >>> model = Model.from_pytorch(my_pytorch_model)
        >>> output = model(input_array)
    """
    
    def __init__(
        self,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        framework: str = "numpy",
        original_model: Optional[Any] = None,
        input_shape: Optional[tuple] = None,
        output_shape: Optional[tuple] = None,
    ):
        """
        Initialize a Model wrapper.
        
        Args:
            forward_fn: A callable that takes numpy array input and returns numpy array output
            framework: The original framework ('numpy', 'pytorch', 'tensorflow', 'jax')
            original_model: Reference to the original model object (for structural analysis)
            input_shape: Expected input shape (excluding batch dimension)
            output_shape: Expected output shape (excluding batch dimension)
        """
        self._forward_fn = forward_fn
        self.framework = framework
        self.original_model = original_model
        self.input_shape = input_shape
        self.output_shape = output_shape
        
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Run forward pass on input.
        
        Args:
            x: Input array (can include batch dimension)
            
        Returns:
            Output array from the model
        """
        return self._forward_fn(x)
    
    def __repr__(self) -> str:
        return f"Model(framework='{self.framework}', input_shape={self.input_shape}, output_shape={self.output_shape})"
    
    @classmethod
    def from_callable(
        cls,
        fn: Callable[[np.ndarray], np.ndarray],
        input_shape: Optional[tuple] = None,
        output_shape: Optional[tuple] = None,
    ) -> "Model":
        """
        Create a Model from any callable (function, lambda, etc.).
        
        Args:
            fn: Any callable that takes and returns numpy arrays
            input_shape: Expected input shape
            output_shape: Expected output shape
            
        Returns:
            Model wrapper
        """
        return cls(
            forward_fn=fn,
            framework="numpy",
            input_shape=input_shape,
            output_shape=output_shape,
        )
    
    @classmethod
    def from_pytorch(cls, model: Any, device: str = "cpu") -> "Model":
        """
        Create a Model from a PyTorch nn.Module.
        
        Args:
            model: PyTorch model (nn.Module)
            device: Device to run inference on ('cpu' or 'cuda')
            
        Returns:
            Model wrapper
        """
        try:
            import torch
        except ImportError:
            raise ImportError(
                "PyTorch is required for from_pytorch(). "
                "Install with: pip install archaeologykit[pytorch]"
            )
        
        model.eval()
        model.to(device)
        
        def forward_fn(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.from_numpy(x).float().to(device)
                output = model(tensor)
                return output.cpu().numpy()
        
        return cls(
            forward_fn=forward_fn,
            framework="pytorch",
            original_model=model,
        )
    
    @classmethod
    def from_tensorflow(cls, model: Any) -> "Model":
        """
        Create a Model from a TensorFlow/Keras model.
        
        Args:
            model: TensorFlow model (tf.keras.Model or similar)
            
        Returns:
            Model wrapper
        """
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError(
                "TensorFlow is required for from_tensorflow(). "
                "Install with: pip install archaeologykit[tensorflow]"
            )
        
        def forward_fn(x: np.ndarray) -> np.ndarray:
            output = model(x, training=False)
            if isinstance(output, tf.Tensor):
                return output.numpy()
            return np.array(output)
        
        return cls(
            forward_fn=forward_fn,
            framework="tensorflow",
            original_model=model,
        )
    
    @classmethod
    def from_jax(cls, apply_fn: Callable, params: Any) -> "Model":
        """
        Create a Model from a JAX model (apply function + parameters).
        
        Args:
            apply_fn: JAX apply function
            params: Model parameters (pytree)
            
        Returns:
            Model wrapper
        """
        def forward_fn(x: np.ndarray) -> np.ndarray:
            output = apply_fn(params, x)
            return np.array(output)
        
        return cls(
            forward_fn=forward_fn,
            framework="jax",
            original_model=(apply_fn, params),
        )
    
    def get_parameters(self) -> Optional[dict]:
        """
        Extract model parameters if available.
        
        Returns:
            Dictionary of parameter names to numpy arrays, or None if not available
        """
        if self.original_model is None:
            return None
            
        if self.framework == "pytorch":
            import torch
            return {
                name: param.detach().cpu().numpy() 
                for name, param in self.original_model.named_parameters()
            }
        elif self.framework == "tensorflow":
            return {
                var.name: var.numpy() 
                for var in self.original_model.trainable_variables
            }
        elif self.framework == "jax":
            # JAX params are typically pytrees, flatten them
            apply_fn, params = self.original_model
            # Basic flattening - could be improved with jax.tree_util
            return {"params": params}
        
        return None
    
    def get_layers(self) -> Optional[list]:
        """
        Get list of layer information if available.
        
        Returns:
            List of layer metadata dicts, or None if not available
        """
        if self.original_model is None:
            return None
            
        if self.framework == "pytorch":
            layers = []
            for name, module in self.original_model.named_modules():
                if name:  # Skip the root module
                    layers.append({
                        "name": name,
                        "type": type(module).__name__,
                        "module": module,
                    })
            return layers
        elif self.framework == "tensorflow":
            layers = []
            for layer in self.original_model.layers:
                layers.append({
                    "name": layer.name,
                    "type": type(layer).__name__,
                    "layer": layer,
                })
            return layers
        
        return None
