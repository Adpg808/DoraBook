import os
import tempfile
import unittest
from pathlib import Path

from dora_book.env import load_dotenv


class LoadDotenvTest(unittest.TestCase):
    def test_loads_simple_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / ".env"
            path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "LLM_API_KEY=test-key",
                        'LLM_MODEL="gpt-test"',
                        "EMPTY_VALUE=",
                    ]
                ),
                encoding="utf-8",
            )
            os.environ.pop("LLM_API_KEY", None)
            os.environ.pop("LLM_MODEL", None)
            loaded = load_dotenv(path)
            self.assertTrue(loaded)
            self.assertEqual(os.environ["LLM_API_KEY"], "test-key")
            self.assertEqual(os.environ["LLM_MODEL"], "gpt-test")
            self.assertEqual(os.environ["EMPTY_VALUE"], "")


if __name__ == "__main__":
    unittest.main()
