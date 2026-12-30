import unittest

from selfplay.demo import analyze
from selfplay.model import Model


class DemoTests(unittest.TestCase):
    def test_analysis(self):
        result = analyze(Model(5), [12], 8)
        self.assertEqual(result["board"][12], 1)
        self.assertNotEqual(result["move"], 12)
        self.assertAlmostEqual(sum(result["visits"].values()), 1)
        self.assertEqual(sum(result["visit_counts"].values()), 8)
        self.assertIsNone(analyze(Model(5), [12], 8, agent="policy")["visit_counts"])

    def test_tactical_agent_reports_only_real_visits(self):
        model = Model(5)
        normal = analyze(model, [12], 8, agent="tactical")
        self.assertEqual(sum(normal["visit_counts"].values()), 8)
        self.assertNotIn("tactic", normal)
        for moves, expected in [
            ([0, 5, 1, 6, 2], "Block"),
            ([0, 5, 1, 6, 2, 7], "Win"),
        ]:
            result = analyze(model, moves, 8, agent="tactical", search_fn=None)
            self.assertEqual(result["move"], 3)
            self.assertEqual(result["tactic"], expected)
            self.assertIsNone(result["visit_counts"])
            self.assertEqual(
                result["policy"], analyze(model, moves, 8, "policy")["policy"]
            )

    def test_bad_history(self):
        with self.assertRaises(ValueError):
            analyze(Model(5), [12, 12], 8)
        with self.assertRaises(ValueError):
            analyze(Model(5), [], 513)
        terminal = [0, 5, 1, 6, 2, 7, 3]
        self.assertEqual(analyze(Model(5), terminal, 8)["outcome"], 1)
        with self.assertRaises(ValueError):
            analyze(Model(5), terminal + [8], 8)

    def test_http(self):
        import json
        import threading
        import urllib.request
        from http.server import HTTPServer

        from selfplay.demo import handler

        server = HTTPServer(("127.0.0.1", 0), handler(Model(5)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url) as response:
                self.assertIn(b"SelfPlay Lab", response.read())
            request = urllib.request.Request(
                url + "/analyze",
                data=json.dumps({"moves": [12], "budget": 8}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response)["board"][12], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
