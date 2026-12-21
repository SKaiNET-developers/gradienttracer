import os
import tempfile
import unittest

import gguf
import torch

from gt.pytorch.io.writer import store_experiment_as_gguf


def read_tensor(reader: gguf.GGUFReader, tensor_index: int) -> torch.Tensor:
    for index, tensor in enumerate(reader.tensors):
        if index == tensor_index:
            shape = tensor.shape
            reshaped_array = tensor.data.reshape(shape)

            return torch.from_numpy(reshaped_array)


def read_description(reader):
    for field in reader.fields:
        if 'description' in field:
            field = reader.get_field(field)
            byte_data = field.parts[field.data[0]].tobytes()
            # Decode the bytes object to a string
            decoded_string = byte_data.decode('utf-8')
            return decoded_string
    return ""


class TestExperiment(unittest.TestCase):
    def test_experiment(self):
        x = torch.randn(3, 3)  # First operand
        y = torch.randn(3, 3)  # Second operand

        # Define a callback for addition
        def addition_op(tensor1, tensor2):
            return tensor1 + tensor2

        with tempfile.TemporaryDirectory() as tmp:
            gguf_file_path = os.path.join(tmp, 'test_experiment.gguf')

            # Tensors are passed by name; the callback gets them in dict order
            store_experiment_as_gguf(
                "Simple addition", {"input_0": x, "input_1": y}, addition_op, gguf_file_path
            )

            # Read back the data from the gguf file
            reader = gguf.GGUFReader(gguf_file_path)
            self.assertEqual(
                ["input_0", "input_1", "result"], [t.name for t in reader.tensors]
            )
            read_operand1 = read_tensor(reader, 0)
            read_operand2 = read_tensor(reader, 1)
            description = read_description(reader)
            read_result = read_tensor(reader, 2)

        # Assert the read values are equal to the original values
        self.assertTrue(torch.allclose(x, read_operand1))
        self.assertTrue(torch.allclose(y, read_operand2))
        self.assertEqual('Simple addition', description)
        self.assertTrue(torch.allclose(addition_op(x, y), read_result))


class TestIntegers(unittest.TestCase):
    """A case keeps its int64 and int32 tensors when it asks for it; by default they are float32."""

    BIG = [0, -1, 16_777_217, 9_007_199_254_740_993, -(2 ** 63), 2 ** 63 - 1]

    def store(self, tmp, **kwargs):
        path = os.path.join(tmp, 'integers.gguf')
        a = torch.tensor(self.BIG, dtype=torch.int64)
        b = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
        c = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=torch.float64)
        store_experiment_as_gguf(
            "Integers", {"input_0": a, "input_1": b, "input_2": c}, lambda x, y, z: x, path, **kwargs
        )
        return gguf.GGUFReader(path)

    def test_integers_are_kept_on_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader = self.store(tmp, integers=True)
            tensors = {t.name: t for t in reader.tensors}
            self.assertEqual(gguf.GGMLQuantizationType.I64, tensors["input_0"].tensor_type)
            self.assertEqual(gguf.GGMLQuantizationType.I32, tensors["input_1"].tensor_type)
            self.assertEqual(gguf.GGMLQuantizationType.F32, tensors["input_2"].tensor_type)
            self.assertEqual(gguf.GGMLQuantizationType.I64, tensors["result"].tensor_type)
            self.assertEqual(self.BIG, tensors["input_0"].data.tolist())
            self.assertEqual(self.BIG, tensors["result"].data.tolist())

    def test_by_default_every_tensor_is_float32(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader = self.store(tmp)
            for tensor in reader.tensors:
                self.assertEqual(gguf.GGMLQuantizationType.F32, tensor.tensor_type, tensor.name)
