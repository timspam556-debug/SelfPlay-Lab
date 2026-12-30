import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from selfplay.game import State
from selfplay.model import Model
from selfplay.tournament import main, match


class TournamentTests(unittest.TestCase):
    def test_equal_agents(self):
        def f(s):
            return s.legal()[0]

        r = match(f, f, [State(3, 3).play(0).play(4), State(3, 3).play(1).play(4)], 42)
        self.assertEqual(r["score"], 0.5)
        self.assertEqual(r["paired_bootstrap_95"], [0.5, 0.5])


class TournamentRuleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "result.json"
        self.seen = set()

    def checkpoint(self, size, config, name="run"):
        folder = self.root / name
        folder.mkdir()
        path = folder / "latest.npz"
        Model(size).save(path)
        if config is not None:
            (folder / "config.json").write_text(json.dumps(config))
        return str(path)

    def run_cli(self, *args):
        def search(state, *args, **kwargs):
            self.seen.add((state.size, state.k))
            return {state.legal()[0]: 1.0}

        argv = ["tournament", "--pairs", "1", "--output", str(self.output), *args]
        with (
            patch("sys.argv", argv),
            patch("selfplay.tournament.NativeSearch", return_value=search),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main()
        return json.loads(self.output.read_text())["config"]

    def assert_rejected(self, *args):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as exc,
        ):
            self.run_cli(*args)
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.seen)
        self.assertFalse(self.output.exists())

    def test_training_rules_reach_search_and_report(self):
        for size, k in [(4, 3), (5, 5)]:
            with self.subTest(size=size, k=k):
                self.seen.clear()
                path = self.checkpoint(size, {"size": size, "k": k}, str(size))
                config = self.run_cli("--compare-threats", "--models", path)
                self.assertEqual(self.seen, {(size, k)})
                self.assertEqual((config["size"], config["k"]), (size, k))

    def test_detached_checkpoint_needs_explicit_rule(self):
        path = self.checkpoint(4, None)
        self.assert_rejected("--compare-threats", "--models", path)
        self.assert_rejected("--compare-threats", "--models", path, "--k", "5")
        config = self.run_cli("--compare-threats", "--models", path, "--k", "3")
        self.assertEqual(self.seen, {(4, 3)})
        self.assertEqual(config["k"], 3)

    def test_explicit_and_multi_model_conflicts(self):
        a = self.checkpoint(5, {"size": 5, "k": 4}, "a")
        b = self.checkpoint(5, {"size": 5, "k": 5}, "b")
        detached = self.checkpoint(5, None, "detached")
        self.assert_rejected("--models", a, b)
        self.assert_rejected("--models", a, detached)
        self.assert_rejected("--models", b, "--k", "4")

    def test_unreadable_config_does_not_allow_explicit_override(self):
        path = self.checkpoint(4, None)
        Path(path).with_name("config.json").write_text("{")
        self.assert_rejected("--models", path, "--k", "3")

    def test_bad_metadata_never_falls_back_to_guessing(self):
        for i, bad in enumerate(
            [
                {"size": 3, "k": 3},
                {"size": 4, "k": 5},
                {"size": 4, "k": True},
                {"size": 4},
                {"size": 4, "k": 3.0},
                [],
            ]
        ):
            with self.subTest(config=bad):
                path = self.checkpoint(4, bad, str(i))
                self.assert_rejected("--models", path)
