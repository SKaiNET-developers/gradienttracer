import numpy
import torch
import gguf
import inspect
import numpy as np


def __ensure_little_endian__(tensor: torch.Tensor) -> torch.Tensor:
    """Ensures the tensor is in Little Endian format."""
    if tensor.dtype.byteorder not in ('<', '=', '|'):
        tensor = tensor.byteswap().newbyteorder('<')
    return tensor


def __convert_to_f32__(tensor: torch.Tensor) -> numpy.ndarray:
    """Converts the tensor to float32 if it is not already."""
    if tensor.dtype != np.float32:
        tensor = tensor.astype(np.float32)
    return tensor


def __as_stored__(tensor: numpy.ndarray, integers: bool) -> numpy.ndarray:
    """The array as the file holds it: float32, or its own int64 or int32 when `integers` is set."""
    if integers and tensor.dtype in (np.int64, np.int32):
        return tensor
    return __convert_to_f32__(tensor)


def store_experiment_as_gguf(experiment_description: str, tensors: dict, operation_callback, gguf_file_path: str, operation_name: str = None, op_params: dict = None, gradients: dict = None, integers: bool = False):
    """
    Perform a mathematical operation on an array of tensors and store the operands, operator, and result in a gguf file.

    :param experiment_description: stores a description of the experiment
    :param tensors: Dictionary containing tensor names and their values
    :param operation_callback: Callback function to perform the operation
    :param gguf_file_path: Path to the gguf file to store the results
    :param operation_name: Name of the operation (if None, uses operation_callback.__name__)
    :param op_params: Dictionary of operation parameters (e.g., {'padding': 1, 'stride': 2})
    :param gradients: Dictionary of gradients, stored as `grad_<key>`: `"input_<i>"` is the gradient
        of the loss with respect to that input, `"result"` the gradient with respect to the result
        (the seed of the backward pass)
    :param integers: If True, an input or a result of dtype int64 or int32 is stored with that
        dtype (GGUF `I64`, `I32`), so every integer is exact. By default every tensor is stored
        as float32, which rounds an integer beyond 2^24. Gradients are always float32.
    """
    # Convert tensors to Little Endian format after detaching them
    tensors_le = {name: __as_stored__(__ensure_little_endian__(tensor.detach().numpy()), integers) for name, tensor in tensors.items()}

    # Perform the operation using the callback and detach the result tensor
    result = operation_callback(*[tensor.detach() for tensor in tensors.values()])
    result_le = __as_stored__(__ensure_little_endian__(result.detach().numpy()), integers)

    # Use provided operation_name, fallback to callback's __name__
    name = operation_name if operation_name else operation_callback.__name__

    # Prepare data to write into gguf file
    writer = gguf.GGUFWriter(gguf_file_path, arch='llama')
    writer.add_description(experiment_description)
    for name_key, tensor_le in tensors_le.items():
        writer.add_tensor(name_key, tensor_le)
    writer.add_name(name)

    # Store operation parameters as custom metadata
    if op_params:
        for param_name, param_value in op_params.items():
            key = f"op.{param_name}"
            if isinstance(param_value, int):
                if param_value < 0:
                    writer.add_int32(key, param_value)
                else:
                    writer.add_uint32(key, param_value)
            elif isinstance(param_value, float):
                writer.add_float32(key, param_value)
            elif isinstance(param_value, str):
                # A named option, e.g. op.average = "macro" for a metric case
                writer.add_string(key, param_value)
            elif isinstance(param_value, (list, tuple)):
                # Store as array of ints (for stride, padding tuples)
                writer.add_array(key, [int(v) for v in param_value])
            else:
                # A parameter that is not written cannot be reproduced by a consumer.
                raise TypeError(
                    f"op_params['{param_name}'] has unsupported type "
                    f"{type(param_value).__name__}; use int, float, str, list or tuple"
                )

    writer.add_tensor("result", result_le)

    if gradients:
        for grad_name, gradient in gradients.items():
            if grad_name != "result" and grad_name not in tensors:
                raise ValueError(f"gradient '{grad_name}' has no tensor of that name")
            of = result if grad_name == "result" else tensors[grad_name]
            if tuple(gradient.shape) != tuple(of.shape):
                raise ValueError(
                    f"gradient '{grad_name}' has shape {tuple(gradient.shape)}, "
                    f"its tensor has {tuple(of.shape)}"
                )
            gradient_le = __convert_to_f32__(__ensure_little_endian__(gradient.detach().numpy()))
            writer.add_tensor(f"grad_{grad_name}", gradient_le)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Experiment data stored in {gguf_file_path}")