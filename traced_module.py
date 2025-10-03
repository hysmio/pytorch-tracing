"""
PyTorch module tracing with Protocol Buffers.

Automatically captures and saves layer activations during forward pass.
"""

from torch import nn
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
import json

# Import protobuf
try:
    import trace_format_pb2 as tf
except ImportError:
    raise ImportError(
        "Please generate protobuf code first:\nprotoc --python_out=. trace_format.proto"
    )


class TracedModule:
    """
    Trace PyTorch module execution with full activation capture.

    Usage:
        tracer = TracedModule(model, store_full_activations=True)
        tracer.start_tracing("my_trace")
        outputs = model(inputs)
        tracer.stop_tracing()
    """

    def __init__(
        self,
        module: nn.Module,
        trace_dir: str = "./traces",
        model_name: str = "model",
        store_full_activations: bool = True,
    ):
        self.module = module
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(exist_ok=True, parents=True)
        self.model_name = model_name
        self.store_full_activations = store_full_activations

        self.hooks = []
        self.trace_data = defaultdict(list)
        self.current_trace = None

        # Create trace file
        self.trace_file = tf.TraceFile()
        self._build_model_metadata()

    def _build_model_metadata(self):
        """Extract model metadata."""
        metadata = self.trace_file.model
        metadata.model_name = self.model_name
        metadata.model_type = type(self.module).__name__

        # Extract from config if available
        if hasattr(self.module, "config"):
            config = self.module.config
            metadata.vocab_size = getattr(config, "vocab_size", 0)
            metadata.hidden_dim = getattr(config, "hidden_size", 0)
            metadata.num_layers = getattr(config, "num_hidden_layers", 0)
            metadata.num_attention_heads = getattr(config, "num_attention_heads", 0)
            metadata.intermediate_size = getattr(config, "intermediate_size", 0)

        # Build layer information
        for name, submodule in self.module.named_modules():
            if not name:
                continue

            layer_info = metadata.layers.add()
            layer_info.name = name

            # Parent path
            parts = name.split(".")
            layer_info.parent = ".".join(parts[:-1]) if len(parts) > 1 else ""

            # Classify layer type
            layer_info.type = self._classify_layer_type(name, type(submodule).__name__)

            # Extract shapes
            if hasattr(submodule, "weight") and submodule.weight is not None:
                layer_info.weight_shape.dims.extend(submodule.weight.shape)
                layer_info.dtype = self._get_data_format(submodule.weight.dtype)

    def _classify_layer_type(self, name: str, module_type: str) -> int:
        """Classify layer for visualization routing."""
        name_lower = name.lower()

        if "embed" in name_lower:
            return tf.EMBEDDING
        elif "attn" in name_lower or "attention" in name_lower:
            if any(x in name_lower for x in ["q_proj", "k_proj", "v_proj", "qkv"]):
                return tf.ATTENTION_QKV
            elif "o_proj" in name_lower or "out_proj" in name_lower:
                return tf.ATTENTION_OUTPUT
            else:
                return tf.ATTENTION_SCORES
        elif "mlp" in name_lower or "ffn" in name_lower:
            if "gate" in name_lower:
                return tf.MLP_GATE
            elif "up" in name_lower:
                return tf.MLP_UP
            elif "down" in name_lower:
                return tf.MLP_DOWN
            else:
                return tf.LINEAR
        elif "norm" in name_lower:
            if "rms" in name_lower:
                return tf.RMS_NORM
            else:
                return tf.LAYER_NORM
        elif "lm_head" in name_lower or "logit" in name_lower:
            return tf.LOGITS
        else:
            return tf.UNKNOWN

    def _get_data_format(self, dtype) -> int:
        """Convert PyTorch dtype to protobuf DataFormat enum."""
        dtype_map = {
            torch.float32: tf.FLOAT32,
            torch.float16: tf.FLOAT16,
            torch.bfloat16: tf.BFLOAT16,
            torch.int8: tf.INT8,
            torch.int32: tf.INT32,
        }
        return dtype_map.get(dtype, tf.FLOAT32)

    def _compute_stats(self, tensor: torch.Tensor):
        """Compute activation statistics."""
        stats = tf.ActivationStats()
        flat = tensor.flatten().float()

        stats.mean = flat.mean().item()
        stats.std = flat.std().item()
        stats.min = flat.min().item()
        stats.max = flat.max().item()
        stats.l2_norm = flat.norm(p=2).item()

        # Percentiles
        percentiles = torch.quantile(
            flat, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=flat.device)
        )
        stats.percentiles.extend(percentiles.cpu().tolist())

        return stats

    def start_tracing(self, trace_name: str = "trace"):
        """Start tracing by registering forward hooks."""
        self.current_trace = trace_name
        self.trace_data.clear()

        def hook_fn(module, input, output, name):
            """Forward hook to capture outputs."""
            if isinstance(output, torch.Tensor):
                self.trace_data[name].append(output.detach().cpu())
            elif isinstance(output, (tuple, list)) and len(output) > 0:
                if isinstance(output[0], torch.Tensor):
                    self.trace_data[name].append(output[0].detach().cpu())

        # Register hooks
        for name, submodule in self.module.named_modules():
            if name:
                hook = submodule.register_forward_hook(
                    lambda m, i, o, n=name: hook_fn(m, i, o, n)
                )
                self.hooks.append(hook)

    def stop_tracing(self):
        """Stop tracing and save all captured data."""
        # Process captured activations
        if self.trace_data:
            trace = self.trace_file.traces.add()
            trace.trace_name = self.current_trace
            trace.step = 0

            for layer_name, activations in self.trace_data.items():
                for tensor in activations:
                    activation = trace.activations.add()
                    activation.layer_name = layer_name
                    activation.shape.dims.extend(tensor.shape)
                    activation.format = self._get_data_format(tensor.dtype)

                    # Always store statistics
                    activation.stats.CopyFrom(self._compute_stats(tensor))

                    # Store full activation if requested
                    if self.store_full_activations:
                        activation.data = tensor.numpy().tobytes()

        # Remove hooks
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        # Save to file
        output_path = self.trace_dir / f"{self.current_trace}.pb"
        with open(output_path, "wb") as f:
            f.write(self.trace_file.SerializeToString())

        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Trace saved to {output_path} ({file_size_mb:.1f} MB)")
        return output_path

    def export_metadata(self):
        """Export model metadata to JSON (for compatibility)."""
        metadata_path = self.trace_dir / "trace_metadata.json"
        metadata = []

        for layer in self.trace_file.model.layers:
            metadata.append(
                {
                    "name": layer.name,
                    "type": tf.LayerType.Name(layer.type),
                    "shape": list(layer.weight_shape.dims)
                    if layer.weight_shape.dims
                    else [],
                    "parent": layer.parent,
                }
            )

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return metadata_path


def load_trace(trace_path: str):
    """Load a trace file."""
    trace_file = tf.TraceFile()
    with open(trace_path, "rb") as f:
        trace_file.ParseFromString(f.read())
    return trace_file


def extract_activation(layer_activation, as_numpy: bool = True):
    """Extract activation tensor from protobuf."""
    shape = list(layer_activation.shape.dims)

    if not layer_activation.data:
        return None

    # Determine dtype
    dtype_map = {
        0: np.float32,  # FLOAT32
        1: np.float16,  # FLOAT16
        2: np.float16,  # BFLOAT16
        3: np.int8,
        4: np.int32,
    }
    dtype = dtype_map.get(layer_activation.format, np.float32)

    # Deserialize
    data = np.frombuffer(layer_activation.data, dtype=dtype)
    tensor = data.reshape(shape)

    return tensor if as_numpy else torch.from_numpy(tensor)
