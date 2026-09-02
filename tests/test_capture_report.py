from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.capture_report import report


class CaptureReportTests(unittest.TestCase):
    def test_summarizes_events_without_binary_contents(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amdlss-capture-test-") as directory:
            path = Path(directory) / "capture.jsonl"
            path.write_text(
                json.dumps({"event": "module", "token": "0x1", "data_size": 3, "capture_file": "module.bin"})
                + "\n"
                + json.dumps({"event": "launch", "sequence": 1, "function": "0x2", "params_size": 4})
                + "\n"
            )
            result = report(path)
        self.assertEqual(result["events"], {"launch": 1, "module": 1})
        self.assertEqual(result["modules"][0]["data_size"], 3)
        self.assertEqual(result["launches"][0]["params_size"], 4)
        self.assertNotIn("contents", result)


if __name__ == "__main__":
    unittest.main()
