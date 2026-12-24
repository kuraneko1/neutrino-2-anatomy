"""Keep the published prompt and tokenizer tied to the same experiment."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.kv.inputs import DIGESTS, REVISION, check_inputs

ROOT = Path(__file__).resolve().parents[1]


class ProbeInputs(unittest.TestCase):
    def test_pinned_inputs_in_both_guides(self):
        for filename in ("reproduce.md", "reproduce.ja.md"):
            text = (ROOT / "docs" / filename).read_text()
            self.assertIn(REVISION, text)
            for key, value in DIGESTS.items():
                self.assertIn(key, text)
                self.assertIn(value, text)

    def test_changed_prompt_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blob = root / "blob"
            blob.touch()
            snapshot = root / "snapshot"
            snapshot.mkdir()
            link = snapshot / "neutrino-2-server.weights"
            link.symlink_to(blob)
            example = {key: hashlib.sha256(key.encode()).hexdigest() for key in DIGESTS}
            with patch.dict(DIGESTS, example, clear=True):
                for key in example:
                    (snapshot / key).write_bytes(key.encode())
                self.assertEqual(check_inputs(link), link)
                for key in example:
                    with self.subTest(key=key):
                        (snapshot / key).write_bytes(b"updated input")
                        with self.assertRaisesRegex(ValueError, key):
                            check_inputs(link)
                        (snapshot / key).write_bytes(key.encode())
