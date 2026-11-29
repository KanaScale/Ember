import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from experiments.run_sglang_custom_ar_screen import wait_ready


class ReadinessTest(unittest.TestCase):
    def test_waits_for_post_warmup_health(self):
        server = MagicMock()
        server.poll.return_value = None
        response = MagicMock()
        response.__enter__.return_value.status = 200
        starting = HTTPError("http://localhost/health", 503, "Starting", {}, None)
        with patch("experiments.run_sglang_custom_ar_screen.urlopen", side_effect=[starting, response]) as request:
            with patch("experiments.run_sglang_custom_ar_screen.time.sleep") as sleep:
                wait_ready("http://localhost", server, time.monotonic() + 10, "/health")
        self.assertEqual([c.args[0] for c in request.call_args_list], ["http://localhost/health"] * 2)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
