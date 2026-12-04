"""Optional native backend, using a stable C ABI and Python evaluator callback."""

import ctypes as ct
from pathlib import Path

from .game import State

CALLBACK = ct.CFUNCTYPE(
    ct.c_int,
    ct.POINTER(ct.c_int),
    ct.c_int,
    ct.c_int,
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
)


class NativeSearch:
    def __init__(self, path=None):
        if path is None:
            root = Path(__file__).resolve().parents[1] / "build"
            candidates = [
                p
                for p in root.rglob("*selfplay_native*")
                if p.suffix in (".so", ".dll", ".dylib")
            ]
            if not candidates:
                raise FileNotFoundError("Build native backend with CMake first")
            path = candidates[0]
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.fn = self.lib.spl_search
        self.fn.argtypes = [
            ct.POINTER(ct.c_int),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_double,
            CALLBACK,
            ct.POINTER(ct.c_double),
        ]
        self.fn.restype = ct.c_int

    def __call__(
        self, state, evaluate, simulations=128, c=1.5, noise=None, *, time_ms=None
    ):
        if state.outcome() is not None or not 1 <= simulations <= 2**31 - 2:
            raise ValueError("Invalid search state or budget")
        n = state.size**2
        board = (ct.c_int * n)(*state.board)
        out = (ct.c_double * n)()
        errors = []
        first = True

        @CALLBACK
        def callback(raw, player, last, prior, value):
            nonlocal first
            try:
                s = State(
                    state.size, state.k, tuple(raw[i] for i in range(n)), player, last
                )
                probs, v = evaluate(s)
                if first and noise is not None:
                    rng, alpha, epsilon = noise
                    actions = s.legal()
                    weights = [float(probs.get(a, 0)) for a in actions]
                    import math

                    if any(not math.isfinite(w) or w < 0 for w in weights):
                        raise ValueError("Invalid prior")
                    total = sum(weights)
                    samples = [rng.gammavariate(alpha, 1) for _ in actions]
                    norm = sum(samples)
                    probs = {
                        a: (1 - epsilon) * (w / total if total else 1 / len(actions))
                        + epsilon * x / norm
                        for a, w, x in zip(actions, weights, samples)
                    }
                first = False
                for a, p in probs.items():
                    if not 0 <= a < n:
                        raise ValueError("Invalid move index")
                    prior[a] = p
                value[0] = v
                return 0
            except BaseException as e:
                errors.append(e)
                return 1

        fn = self.fn
        extra = ()
        if time_ms is not None:
            fn = self.lib.spl_search_timed
            fn.argtypes = self.fn.argtypes + [ct.c_double]
            fn.restype = ct.c_int
            extra = (time_ms,)
        status = fn(
            board,
            state.size,
            state.k,
            state.player,
            state.last,
            simulations,
            c,
            callback,
            out,
            *extra,
        )
        if errors:
            raise errors[0]
        if status:
            raise ValueError(f"Native search failed (status {status})")
        return {a: out[a] for a in state.legal()}


BATCH_CALLBACK = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_int,
    ct.POINTER(ct.c_int),
    ct.POINTER(ct.c_int),
    ct.POINTER(ct.c_int),
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
)


class NativeBatchSearch(NativeSearch):
    def __init__(self, path=None):
        super().__init__(path)
        self.batch_fn = self.lib.spl_batch_search
        ip = ct.POINTER(ct.c_int)
        self.batch_fn.argtypes = [
            ct.c_int,
            ip,
            ct.c_int,
            ct.c_int,
            ip,
            ip,
            ct.c_int,
            ct.c_double,
            BATCH_CALLBACK,
            ct.POINTER(ct.c_double),
        ]
        self.batch_fn.restype = ct.c_int

    def __call__(self, states, evaluate_batch, simulations=128, c=1.5, noises=None):
        import math

        if not states:
            return []
        size, k = states[0].size, states[0].k
        if any(s.size != size or s.k != k or s.outcome() is not None for s in states):
            raise ValueError("Incompatible states")
        if not 1 <= simulations <= 2**31 - 2:
            raise ValueError("Invalid simulation budget")
        count = len(states)
        cells = size * size
        if noises is not None and len(noises) != count:
            raise ValueError("Invalid noise count")
        boards = (ct.c_int * (count * cells))(*(v for s in states for v in s.board))
        players = (ct.c_int * count)(*(s.player for s in states))
        lasts = (ct.c_int * count)(*(s.last for s in states))
        out = (ct.c_double * (count * cells))()
        errors = []
        first = True

        @BATCH_CALLBACK
        def callback(n, b, p, last_moves, prior, value):
            nonlocal first
            try:
                positions = [
                    State(
                        size,
                        k,
                        tuple(b[i * cells + j] for j in range(cells)),
                        p[i],
                        last_moves[i],
                    )
                    for i in range(n)
                ]
                preds = list(evaluate_batch(positions))
                if len(preds) != n:
                    raise ValueError("Batch prediction count mismatch")
                for i, (s, (probs, v)) in enumerate(zip(positions, preds)):
                    if first and noises is not None and noises[i] is not None:
                        rng, alpha, epsilon = noises[i]
                        actions = s.legal()
                        weights = [float(probs.get(a, 0)) for a in actions]
                        if any(not math.isfinite(w) or w < 0 for w in weights):
                            raise ValueError("Invalid prior")
                        total = sum(weights)
                        samples = [rng.gammavariate(alpha, 1) for _ in actions]
                        norm = sum(samples)
                        probs = {
                            a: (1 - epsilon)
                            * (w / total if total else 1 / len(actions))
                            + epsilon * x / norm
                            for a, w, x in zip(actions, weights, samples)
                        }
                    for a, w in probs.items():
                        if not 0 <= a < cells:
                            raise ValueError("Invalid move index")
                        prior[i * cells + a] = w
                    value[i] = v
                first = False
                return 0
            except BaseException as e:
                errors.append(e)
                return 1

        status = self.batch_fn(
            count, boards, size, k, players, lasts, simulations, c, callback, out
        )
        if errors:
            raise errors[0]
        if status:
            raise ValueError(f"Native batch search failed (status {status})")
        return [
            {a: out[i * cells + a] for a in s.legal()} for i, s in enumerate(states)
        ]
