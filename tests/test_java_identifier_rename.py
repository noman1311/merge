import unittest

from adversarial.attacks.java_identifier_rename import rename_one_parameter


class TestJavaParameterRename(unittest.TestCase):
    def test_simple_parameter(self):
        code = """
        int calculate(int value) {
            return value + 10;
        }
        """
        result = rename_one_parameter(code, seed=1)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(result.new_name, result.code)
        self.assertNotIn("return value + 10", result.code)
        self.assertIn(f"return {result.new_name} + 10", result.code)

    def test_parameter_as_method_receiver(self):
        code = """
        int calculate(String text) {
            return text.length();
        }
        """
        result = rename_one_parameter(code, seed=2)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(f"{result.new_name}.length()", result.code)

    def test_parameter_as_field_receiver(self):
        code = """
        int calculate(MyObject obj) {
            return obj.value;
        }
        """
        result = rename_one_parameter(code, seed=3)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(f"{result.new_name}.value", result.code)

    def test_parameter_as_array_receiver(self):
        code = """
        int calculate(int[] values) {
            return values[0];
        }
        """
        result = rename_one_parameter(code, seed=6)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(f"{result.new_name}[0]", result.code)

    def test_shadowing_or_same_name_declaration_is_skipped(self):
        code = """
        int calculate(int value) {
            {
                int value = 10;
                return value;
            }
        }
        """
        result = rename_one_parameter(code, seed=4)
        self.assertFalse(result.changed)

    def test_method_reference_is_skipped(self):
        code = """
        void process(MyObject obj) {
            Runnable r = obj::execute;
        }
        """
        result = rename_one_parameter(code, seed=5)
        self.assertFalse(result.changed)

    def test_parameter_passed_as_argument(self):
        code = """
        int calculate(int value) {
            return Math.abs(value);
        }
        """
        result = rename_one_parameter(code, seed=7)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(f"Math.abs({result.new_name})", result.code)

    def test_lambda_capture(self):
        code = """
        String transform(String prefix, String item) {
            return items.stream()
                .map(x -> prefix + x)
                .collect(Collectors.joining());
        }
        """
        result = rename_one_parameter(code, seed=10)
        self.assertTrue(result.changed, result.reason)
        self.assertIn(result.new_name, result.code)

    def test_catch_parameter_does_not_block_rename(self):
        code = """
        int calculate(int value) {
            try {
                return value;
            } catch (Exception ex) {
                return value + 1;
            }
        }
        """
        result = rename_one_parameter(code, seed=11)
        self.assertTrue(result.changed, result.reason)

    def test_resource_variable_does_not_block_rename(self):
        code = """
        int calculate(int value) {
            try (java.io.InputStream in =
                    new java.io.ByteArrayInputStream(new byte[0])) {
                return value;
            } catch (Exception ex) {
                return -1;
            }
        }
        """
        result = rename_one_parameter(code, seed=12)
        self.assertTrue(result.changed, result.reason)

    def test_nested_block_with_different_variable(self):
        code = """
        int calculate(int value) {
            {
                int temporary = 10;
                return value + temporary;
            }
        }
        """
        result = rename_one_parameter(code, seed=13)
        self.assertTrue(result.changed, result.reason)

    def test_multiple_parameters(self):
        code = """
        int calculate(int first, int second) {
            return first + second;
        }
        """
        result = rename_one_parameter(code, seed=14)
        self.assertTrue(result.changed, result.reason)
        self.assertIn("second", result.code)
        self.assertNotIn("first", result.code.split("{")[0])


if __name__ == "__main__":
    unittest.main()
