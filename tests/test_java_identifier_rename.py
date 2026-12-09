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
        self.assertTrue(result.changed)
        self.assertIn(result.new_name, result.code)
        self.assertNotIn("return value + 10", result.code)

    def test_parameter_as_method_receiver(self):
        code = """
        int calculate(String text) {
            return text.length();
        }
        """
        result = rename_one_parameter(code, seed=2)
        self.assertTrue(result.changed)

    def test_parameter_as_field_receiver(self):
        code = """
        int calculate(MyObject obj) {
            return obj.value;
        }
        """
        result = rename_one_parameter(code, seed=3)
        self.assertTrue(result.changed)

    def test_shadowing_or_same_name_declaration(self):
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


if __name__ == "__main__":
    unittest.main()
