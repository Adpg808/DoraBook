import unittest

from dora_book.http import redact_url


class RedactUrlTest(unittest.TestCase):
    def test_redacts_sensitive_query_values(self) -> None:
        url = "https://example.test/search?q=book&key=secret&api_token=token&safe=value"

        redacted = redact_url(url)

        self.assertIn("q=book", redacted)
        self.assertIn("key=REDACTED", redacted)
        self.assertIn("api_token=REDACTED", redacted)
        self.assertIn("safe=value", redacted)
        self.assertNotIn("secret", redacted)
        self.assertNotIn("api_token=token", redacted)


if __name__ == "__main__":
    unittest.main()
