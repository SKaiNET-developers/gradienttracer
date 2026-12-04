import os
import tempfile
import unittest

from gt.core import find_test_suites, iterate_and_execute

USE_CASE = '''
import torch
from gt.core import Executable


@Executable("{name}", op_type="add")
def add():
    a = torch.tensor([1.0, 2.0])
    return [a, a], a + a
'''


def write_suite(root, suite, use_cases=("UC-001",)):
    path = os.path.join(root, suite)
    os.makedirs(path)
    for use_case in use_cases:
        with open(os.path.join(path, f"{use_case}.py"), "w") as f:
            f.write(USE_CASE.format(name=f"{suite} {use_case}"))
    return path


class TestFindTestSuites(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.first = write_suite(self.root, "TS-001")
        self.second = write_suite(self.root, "TS-002", ("UC-001", "UC-002"))
        os.makedirs(os.path.join(self.root, "notes"))

    def test_a_folder_of_suites_gives_every_suite_sorted(self):
        self.assertEqual([self.first, self.second], find_test_suites(self.root))

    def test_a_suite_folder_is_one_suite(self):
        self.assertEqual([self.second], find_test_suites(self.second))

    def test_a_suite_folder_with_a_trailing_separator_is_one_suite(self):
        self.assertEqual([self.second], find_test_suites(self.second + os.sep))

    def test_a_suite_folder_given_as_dot_is_one_suite(self):
        here = os.getcwd()
        os.chdir(self.second)
        try:
            self.assertEqual(["."], find_test_suites("."))
        finally:
            os.chdir(here)

    def test_running_a_folder_of_suites_runs_every_use_case(self):
        results = iterate_and_execute(self.root)
        self.assertEqual(
            ["TS_001_UC_001.add", "TS_002_UC_001.add", "TS_002_UC_002.add"],
            [r["name"] for r in results],
        )

    def test_running_one_suite_runs_only_its_use_cases(self):
        results = iterate_and_execute(self.second)
        self.assertEqual(["TS-002", "TS-002"], [r["test_suite"] for r in results])
        self.assertEqual(["UC-001", "UC-002"], [r["use_case"] for r in results])
        self.assertEqual("TS-002 UC-002", results[1]["description"])


if __name__ == "__main__":
    unittest.main()
