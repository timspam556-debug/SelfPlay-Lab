"""Train policy/value networks with independent games and batched leaf evaluation."""
import argparse,json,random,time
from collections import deque
from pathlib import Path
import numpy as np
from .game import State
from .model import Model
from .augment import augment
from .batched import batch_search

def generate(model,size,k,budget,seeds):
    rng=[random.Random(s) for s in seeds]
    states=[State(size,k) for _ in seeds]
    history=[[] for _ in seeds]
    active=list(range(len(seeds)))
    while active:
        policies=batch_search([states[i] for i in active],model.evaluate_batch,budget,
                              noises=[(rng[i],.3,.25) for i in active])
        for i,pi in zip(active,policies):
            s=states[i]
            t=np.zeros(size**2)
            for a,p in pi.items():t[a]=p
            history[i].append((model.encode(s),np.array(s.board)==0,t,s.player))
            states[i]=s.play(rng[i].choices(list(pi),weights=list(pi.values()))[0])
        active=[i for i in active if states[i].outcome() is None]
    return [[(x,m,p,z*states[i].outcome()) for x,m,p,z in h] for i,h in enumerate(history)]

def main():
    p=argparse.ArgumentParser()
    for name,default in [("size",5),("k",4),("iterations",8),("games",32),("simulations",32),("seed",42),("updates",50),("batch",64),("game-batch",8),("channels",32),("blocks",3)]:
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--model",choices=["numpy","torch"],default="torch")
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",default="runs/batched")
    a=p.parse_args()
    if min(a.iterations,a.games,a.simulations,a.updates,a.batch,a.game_batch,a.channels,a.blocks)<1:p.error("Positive budgets required")
    if a.model=="torch":
        from .torch_model import TorchModel
        model=TorchModel(a.size,a.channels,a.blocks,a.seed,a.device)
        ext="pt"
    else:model=Model(a.size,seed=a.seed);ext="npz"
    rng=random.Random(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(vars(a),indent=2))
    model.save(out/f"initial.{ext}")
    buffer=deque(maxlen=30000);records=[]
    for i in range(1,a.iterations+1):
        start=time.perf_counter()
        seeds=[rng.getrandbits(64) for _ in range(a.games)]
        for j in range(0,a.games,a.game_batch):
            for game in generate(model,a.size,a.k,a.simulations,seeds[j:j+a.game_batch]):buffer.extend(game)
        elapsed=time.perf_counter()-start
        losses=[]
        for _ in range(a.updates):
            samples=rng.sample(list(buffer),min(a.batch,len(buffer)))
            x,m,t,z=map(np.asarray,zip(*[augment(*e,a.size,rng) for e in samples]))
            losses.append(model.update(x,m,t,z))
        row={"iteration":i,"loss":float(np.mean(losses)),"buffer":len(buffer),"selfplay_seconds":elapsed,"games_per_second":a.games/elapsed}
        records.append(row);print(json.dumps(row),flush=True)
        model.save(out/f"latest.{ext}")
        (out/"metrics.json").write_text(json.dumps(records,indent=2))
if __name__=="__main__":main()
