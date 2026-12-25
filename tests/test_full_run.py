"""Exercise the full-run launcher without PyTorch, datasets or a GPU."""

import runpy
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch


class FullRunTest(TestCase):
    def test_published_scores_do_not_skip_training_and_local_runs_resume(self):
        source = Path(__file__).resolve().parents[1] / "scripts" / "full_run.py"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "scripts" / source.name
            launcher.parent.mkdir()
            launcher.write_bytes(source.read_bytes())
            published = root / "results" / "full"
            published.mkdir(parents=True)
            example = published / "layer12_embedding.json"
            example.write_text("published")
            output = root / "cache" / "full"

            def simulate(command, check):
                self.assertTrue(check)
                states = command[command.index("--cache") + 1]
                self.assertEqual(states, output / "states")
                if command[1].name == "cache_states.py":
                    states.mkdir(parents=True)
                    (states / "info.json").write_text("{}")
                else:
                    self.assertEqual(command[1].name, "run_probe.py")
                    self.assertEqual(command[command.index("--results") + 1], output / "results")

            with patch.object(sys, "argv", [str(launcher)]), redirect_stdout(StringIO()), \
                    patch("subprocess.run", side_effect=simulate) as run:
                runpy.run_path(str(launcher))
                self.assertEqual(run.call_count, 22)  # cache plus 21 configurations
                run.reset_mock()
                (output / "results" / example.name).write_text("{}")
                runpy.run_path(str(launcher))
                self.assertEqual(run.call_count, 20)
                self.assertEqual(example.read_text(), "published")
                self.assertFalse((published / "data.json").exists())
