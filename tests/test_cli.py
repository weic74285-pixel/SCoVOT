"""Public CLI must remain inspectable before the GPU stack is installed."""
import subprocess
import sys
import unittest


class CommandLineTests(unittest.TestCase):
    def test_help_does_not_import_training_dependencies(self):
        code = (
            "import sys; from scovot.cli import build_parser; "
            "p=build_parser(); p.format_help(); "
            "assert 'torch' not in sys.modules; assert 'anndata' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_training_requires_explicit_input_and_output(self):
        from scovot.cli import build_parser
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["train"])

    def test_prefix_cannot_write_outside_output_directory(self):
        from argparse import Namespace
        from scovot.train import train
        for prefix in ["../old_", "folder/output", "..\\old_"]:
            with self.assertRaisesRegex(ValueError, "filename prefix"):
                train(Namespace(prefix=prefix))


if __name__ == "__main__":
    unittest.main()
