"""Optional native backend, using a stable C ABI and Python evaluator callback."""
import ctypes as ct
from pathlib import Path
from .game import State

CALLBACK=ct.CFUNCTYPE(ct.c_int,ct.POINTER(ct.c_int),ct.c_int,ct.c_int,
                     ct.POINTER(ct.c_double),ct.POINTER(ct.c_double))

class NativeSearch:
    def __init__(self,path=None):
        if path is None:
            root=Path(__file__).resolve().parents[1]/"build"
            candidates=[p for p in root.rglob("*selfplay_native*")
                        if p.suffix in (".so",".dll",".dylib")]
            if not candidates:
                raise FileNotFoundError("Build native backend with CMake first")
            path=candidates[0]
        self.lib=ct.CDLL(str(Path(path).resolve()))
        self.fn=self.lib.spl_search
        self.fn.argtypes=[ct.POINTER(ct.c_int),ct.c_int,ct.c_int,ct.c_int,ct.c_int,
                          ct.c_int,ct.c_double,CALLBACK,ct.POINTER(ct.c_double)]
        self.fn.restype=ct.c_int

    def __call__(self,state,evaluate,simulations=128,c=1.5,noise=None):
        if noise is not None:
            raise ValueError("Native root noise is not implemented")
        if state.outcome() is not None or not 1<=simulations<=2**31-2:
            raise ValueError("Invalid search state or budget")
        n=state.size**2
        board=(ct.c_int*n)(*state.board)
        out=(ct.c_double*n)()
        errors=[]
        @CALLBACK
        def callback(raw,player,last,prior,value):
            try:
                s=State(state.size,state.k,tuple(raw[i] for i in range(n)),player,last)
                probs,v=evaluate(s)
                for a,p in probs.items():
                    if not 0<=a<n: raise ValueError("Invalid move index")
                    prior[a]=p
                value[0]=v
                return 0
            except BaseException as e:
                errors.append(e)
                return 1
        status=self.fn(board,state.size,state.k,state.player,state.last,simulations,c,callback,out)
        if errors: raise errors[0]
        if status: raise ValueError(f"Native search failed (status {status})")
        return {a:out[a] for a in state.legal()}
