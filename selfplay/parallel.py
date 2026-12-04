"""Process-based self-play with per-game seeds and immutable iteration snapshots."""

import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from .search import search


def _game(task):
    from .train import self_play

    model, size, k, budget, seed, backend = task
    fn = search
    if backend == "native":
        from .native import NativeSearch

        fn = NativeSearch()
    return self_play(model, size, k, budget, random.Random(seed), fn)


class SelfPlayPool:
    def __init__(self, workers):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers
        self.pool = None

    def __enter__(self):
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=get_context("spawn")
            )
        return self

    def generate(self, model, size, k, budget, seeds, backend):
        tasks = [(model, size, k, budget, seed, backend) for seed in seeds]
        return list(self.pool.map(_game, tasks) if self.pool else map(_game, tasks))

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown()
