import os
import tempfile
import unittest

import gguf
import numpy as np
import torch

from gt.core import compute_gradients, exec_and_store, iterate_and_execute
from gt.pytorch.io.writer import store_experiment_as_gguf

USE_CASES = '''
import torch
from gt.core import Executable


@Executable("product, loss is the sum", op_type="multiply", gradients=True)
def ones_seed():
    a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = torch.tensor([4.0, 5.0, 6.0])
    return [a, b], a * b


@Executable("product with a seed", op_type="multiply", gradients=True)
def with_seed():
    a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)
    return [a, b], a * b, torch.tensor([1.0, 0.0, -2.0])


@Executable("product, no gradients", op_type="multiply")
def forward_only():
    a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    return [a, a], a * a
'''


def tensors_of(path):
    return {t.name: np.array(t.data) for t in gguf.GGUFReader(path).tensors}


class TestComputeGradients(unittest.TestCase):

    def test_without_a_seed_the_loss_is_the_sum_of_the_result(self):
        a = torch.tensor([1.0, 2.0], requires_grad=True)
        b = torch.tensor([3.0, 4.0])
        gradients = compute_gradients([a, b], a * b)
        self.assertEqual({"result", "input_0"}, set(gradients))
        self.assertEqual([3.0, 4.0], gradients["input_0"].tolist())
        self.assertEqual([1.0, 1.0], gradients["result"].tolist())

    def test_a_seed_weights_the_result(self):
        a = torch.tensor([1.0, 2.0], requires_grad=True)
        b = torch.tensor([3.0, 4.0], requires_grad=True)
        gradients = compute_gradients([a, b], a * b, torch.tensor([2.0, -1.0]))
        self.assertEqual([6.0, -4.0], gradients["input_0"].tolist())
        self.assertEqual([2.0, -2.0], gradients["input_1"].tolist())
        self.assertEqual([2.0, -1.0], gradients["result"].tolist())

    def test_a_seed_of_another_shape_is_rejected(self):
        a = torch.tensor([1.0, 2.0], requires_grad=True)
        with self.assertRaises(ValueError):
            compute_gradients([a], a * a, torch.tensor([1.0]))

    def test_no_input_that_requires_a_gradient_is_rejected(self):
        a = torch.tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_gradients([a], a * a)


class TestGradientsAreStored(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        suite = os.path.join(self.root, "src", "TS-001")
        os.makedirs(suite)
        with open(os.path.join(suite, "UC-001.py"), "w") as f:
            f.write(USE_CASES)
        self.results = os.path.join(self.root, "results")
        exec_and_store(os.path.join(self.root, "src"), self.results, generate_dot=False)

    def stored(self, name):
        return tensors_of(os.path.join(self.results, "TS-001", f"TS_001_UC_001.{name}.gguf"))

    def test_a_gradient_is_stored_for_each_input_that_requires_one(self):
        tensors = self.stored("ones_seed")
        self.assertEqual({"input_0", "input_1", "result", "grad_input_0", "grad_result"}, set(tensors))
        self.assertEqual([4.0, 5.0, 6.0], tensors["grad_input_0"].tolist())
        self.assertEqual([1.0, 1.0, 1.0], tensors["grad_result"].tolist())
        self.assertEqual(np.float32, tensors["grad_input_0"].dtype)

    def test_the_seed_is_stored_as_the_gradient_of_the_result(self):
        tensors = self.stored("with_seed")
        self.assertEqual([1.0, 0.0, -2.0], tensors["grad_result"].tolist())
        self.assertEqual([4.0, 0.0, -12.0], tensors["grad_input_0"].tolist())
        self.assertEqual([1.0, 0.0, -6.0], tensors["grad_input_1"].tolist())

    def test_a_case_without_gradients_stores_none(self):
        self.assertEqual({"input_0", "input_1", "result"}, set(self.stored("forward_only")))

    def test_a_seed_without_gradients_true_is_rejected(self):
        suite = os.path.join(self.root, "bad", "TS-002")
        os.makedirs(suite)
        with open(os.path.join(suite, "UC-001.py"), "w") as f:
            f.write(USE_CASES.replace(', gradients=True)\ndef with_seed', ')\ndef with_seed'))
        with self.assertRaises(ValueError):
            iterate_and_execute(os.path.join(self.root, "bad"))


class TestWriterRejectsAWrongGradient(unittest.TestCase):

    def store(self, gradients):
        x = torch.ones(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            store_experiment_as_gguf(
                experiment_description="gradients",
                tensors={"input_0": x},
                operation_callback=lambda t: t,
                gguf_file_path=os.path.join(tmp, "case.gguf"),
                operation_name="identity",
                gradients=gradients,
            )

    def test_a_gradient_of_another_shape(self):
        with self.assertRaises(ValueError):
            self.store({"input_0": torch.ones(2)})

    def test_a_gradient_of_an_unknown_tensor(self):
        with self.assertRaises(ValueError):
            self.store({"input_7": torch.ones(2, 2)})


if __name__ == "__main__":
    unittest.main()
