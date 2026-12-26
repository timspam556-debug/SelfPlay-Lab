"""Evaluate fixed checkpoints at identical budgets; retain paired game traces."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from selfplay.evaluate import Rollout
from selfplay.game import State
from selfplay.native import NativeBatchSearch
from selfplay.torch_model import TorchModel


def make_openings(pairs, seed):
    rng = random.Random(seed)
    openings = []
    for _ in range(pairs):
        s = State(5, 4)
        moves = []
        for _ in range(2):
            a = rng.choice(s.legal())
            moves.append(a)
            s = s.play(a)
        openings.append((s, moves))
    return openings


def run(candidate, opponent, search, openings, budget, seed):
    states = [s for s, _ in openings for _ in range(2)]
    histories = [list(m) for _, m in openings for _ in range(2)]
    signs = [1, -1] * len(openings)
    while True:
        active = [i for i, s in enumerate(states) if s.outcome() is None]
        if not active:
            break
        for use_candidate, model in ((True, candidate), (False, opponent)):
            group = [i for i in active if states[i].outcome() is None and (states[i].player == signs[i]) == use_candidate]
            if not group:
                continue
            policies = search([states[i] for i in group], model.evaluate_batch, budget)
            for i, policy in zip(group, policies, strict=True):
                move = max(policy, key=policy.get)
                histories[i].append(move)
                states[i] = states[i].play(move)
    outcomes = [s.outcome() * sign for s, sign in zip(states, signs, strict=True)]
    games = [dict(pair=i//2, candidate_side=signs[i], moves=moves, candidate_outcome=outcomes[i]) for i,moves in enumerate(histories)]
    paired = (np.array(outcomes).reshape(-1,2)+1).mean(1)/2
    rng = np.random.default_rng(seed)
    draws = paired[rng.integers(0,len(paired),(5000,len(paired)))].mean(1)
    return dict(wins=outcomes.count(1),draws=outcomes.count(0),losses=outcomes.count(-1),pairs=len(openings),score=float(paired.mean()),paired_bootstrap_95=np.quantile(draws,[.025,.975]).tolist(),games=games)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pairs', type=int, default=12)
    p.add_argument('--seed', type=int, default=98321)
    p.add_argument('--output', required=True)
    args=p.parse_args()
    output=Path(args.output)
    if args.pairs<1 or output.exists():
        p.error('Positive pair count and new output path required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths={'candidate':'experiments/native_gated/best.pt','initial':'experiments/native_gated/initial.pt'}
    candidate=TorchModel.load(paths['candidate'])
    initial=TorchModel.load(paths['initial'])
    openings=make_openings(args.pairs,args.seed)
    search=NativeBatchSearch()
    rows=[]
    for budget in (16,64,128):
        for name, opponent in (('initial',initial),('rollout',Rollout(args.seed+1))):
            row=dict(budget=budget,opponent=name,**run(candidate,opponent,search,openings,budget,args.seed+2))
            rows.append(row)
            print({k:v for k,v in row.items() if k!='games'},flush=True)
    payload=dict(checkpoints={k:{'path':v,'sha256':hashlib.sha256(Path(v).read_bytes()).hexdigest()} for k,v in paths.items()},opening_seed=args.seed,rollout_seed=args.seed+1,bootstrap_seed=args.seed+2,bootstrap_repetitions=5000,training_seeds_evaluated=1,torch=torch.__version__,numpy=np.__version__,pairs=args.pairs,results=rows)
    output.write_text(json.dumps(payload,indent=2)+'\n')


if __name__=='__main__':
    main()
