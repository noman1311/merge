import unittest

from adversarial.semantic_validation import (
    validate_transformation
)


class TestSemanticValidation(unittest.TestCase):

    def test_simple_parameter_rename(self):
        original = """
        int calculate(int value) {
            return value + 10;
        }
        """

        transformed = """
        int calculate(int renamedVar1) {
            return renamedVar1 + 10;
        }
        """

        result = validate_transformation(
            original, transformed
        )

        self.assertEqual(
            result["original_compilation"], "passed"
        )

        self.assertEqual(
            result["transformed_compilation"], "passed"
        )

        self.assertEqual(
            result["bytecode_comparison"], "identical"
        )

    def test_changed_behavior_changes_bytecode(self):
        original = """
        int calculate(int value) {
            return value + 10;
        }
        """

        transformed = """
        int calculate(int renamedVar1) {
            return renamedVar1 + 20;
        }
        """

        result = validate_transformation(
            original, transformed
        )

        self.assertEqual(
            result["original_compilation"], "passed"
        )

        self.assertEqual(
            result["transformed_compilation"], "passed"
        )

        self.assertEqual(
            result["bytecode_comparison"], "different"
        )


if __name__ == "__main__":
    unittest.main()
