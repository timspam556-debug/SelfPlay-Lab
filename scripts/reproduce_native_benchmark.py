"""Repeat fixed-workload Python/native comparisons and preserve raw measurements."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from selfplay.batch_train import generate
from selfplay.batched import batch_search
from selfplay.native import NativeBatchSearch
from selfplay.torch_model import TorchModel


def digest(games):
    h = hashlib.sha256()
    for game in games:
        h.update(len(game).to_bytes(4, 'little'))
        for row in game:
            for value in row:
                x = np.asarray(value, dtype='<f8')
                h.update(x.tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='experiments/torch_5x5/latest.pt')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = TorchModel.load(args.model, 'cpu')
    engines = {'python': batch_search, 'native': NativeBatchSearch()}
    rows = []
    output = Path(args.output)
    if output.exists():
        p.error('Output already exists; preserve original measurements')
    for b in (4, 16, 32):
        seeds = list(range(b))
        for fn in engines.values():
            generate(model, model.size, 4, 32, seeds, search_fn=fn)
        for repetition in range(3):
            order = list(engines)
            if (repetition + (4, 16, 32).index(b)) % 2:
                order.reverse()
            results = {}
            for name in order:
                start = time.perf_counter()
                games = generate(model, model.size, 4, 32, seeds, search_fn=engines[name])
                elapsed = time.perf_counter() - start
                results[name] = games
                rows.append(dict(batch=b, repetition=repetition+1, order=order, backend=name, seconds=elapsed, games=len(games), positions=sum(map(len,games)), games_per_second=len(games)/elapsed, trajectory_sha256=digest(games)))
            for g,h in zip(results['python'],results['native'],strict=True):
                for x,y in zip(g,h,strict=True):
                    for u,v in zip(x,y,strict=True):
                        np.testing.assert_array_equal(u,v)
            print(b,repetition+1,[(r['backend'],round(r['games_per_second'],2)) for r in rows[-2:]],flush=True)
    medians = []
    for b in (4,16,32):
        med = {name:statistics.median(r['games_per_second'] for r in rows if r['batch']==b and r['backend']==name) for name in engines}
        medians.append(dict(batch=b, games_per_second=med, ratio=med['native']/med['python']))
    cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), platform.processor()) if Path('/proc/cpuinfo').is_file() else platform.processor()
    payload = dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), checkpoint=args.model, checkpoint_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),cpu=cpu,logical_cpu_count=os.cpu_count(),torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),env={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},simulations=32,seed='0..batch-1',warmup='one full generation per backend per batch',records=rows,medians=medians)
    output.write_text(json.dumps(payload,indent=2)+'\n')
    print(medians)


if __name__ == '__main__':
    main()
