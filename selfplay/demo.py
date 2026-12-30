"""Local interactive analysis server, using only the standard HTTP library."""

import argparse
import json
import random
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .duel import load_model
from .game import State
from .search import search, uniform_evaluator
from .tactical import ThreatEvaluator, forced_moves


def analyze(model, moves, budget, agent="trained", seed=42, search_fn=search):
    if type(budget) is not int or not 1 <= budget <= 512:
        raise ValueError("Budget must be 1..512")
    if not isinstance(moves, list) or len(moves) > model.size**2:
        raise ValueError("Invalid move history")
    s = State(model.size, 4)
    for a in moves:
        if type(a) is not int:
            raise ValueError("Moves must be integers")
        s = s.play(a)
    result = {
        "board": s.board,
        "player": s.player,
        "outcome": s.outcome(),
        "size": s.size,
        "last": s.last,
    }
    if s.outcome() is not None:
        return result
    start = time.perf_counter()
    policy, value = model.evaluate(s)
    searched = agent in ("trained", "rollout")
    if agent == "trained":
        pi = search_fn(s, model.evaluate, budget)
    elif agent == "tactical":
        forced = forced_moves(s)
        if forced:
            move = forced[0]
            result["tactic"] = "Win" if s.play(move).outcome() == s.player else "Block"
            pi = {a: float(a == move) for a in s.legal()}
        else:
            searched = True
            pi = search_fn(s, ThreatEvaluator(model).evaluate, budget)
    elif agent == "rollout":
        pi = search_fn(s, uniform_evaluator(random.Random(seed)), budget)
    elif agent == "alpha":
        from .alphabeta import AlphaBeta

        move = AlphaBeta(depth=8, time_ms=50).choose(s)
        pi = {a: float(a == move) for a in s.legal()}
    elif agent == "policy":
        pi = policy
    else:
        raise ValueError("Unknown agent")
    result.update(
        {
            "policy": policy,
            "visits": pi,
            "visit_counts": (
                {a: round(p * budget) for a, p in pi.items()} if searched else None
            ),
            "value": value,
            "move": max(pi, key=pi.get),
            "latency_ms": 1000 * (time.perf_counter() - start),
        }
    )
    return result


def handler(model, search_fn=search):
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status, body, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send_data(
                    200,
                    (Path(__file__).parent / "web" / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            else:
                self.send_data(404, b"Not found", "text/plain")

        def do_POST(self):
            if self.path != "/analyze":
                return self.send_data(404, b"Not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16384:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(n))
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object")
                result = analyze(
                    model,
                    data.get("moves", []),
                    data.get("budget", 64),
                    data.get("agent", "trained"),
                    search_fn=search_fn,
                )
                self.send_data(200, json.dumps(result).encode(), "application/json")
            except (ValueError, TypeError, KeyError) as e:
                self.send_data(
                    400, json.dumps({"error": str(e)}).encode(), "application/json"
                )

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="experiments/native_gated/best.pt")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args()
    import torch

    torch.set_num_threads(1)
    if not Path(a.model).is_file():
        p.error(f"Checkpoint not found: {a.model}")
    model = load_model(a.model)
    if model.size != 5:
        p.error("Demo expects a 5x5 connect-four checkpoint")
    try:
        from .native import NativeSearch

        search_fn = NativeSearch()
    except FileNotFoundError:
        search_fn = search
    server = HTTPServer((a.host, a.port), handler(model, search_fn))
    print(f"Open http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
