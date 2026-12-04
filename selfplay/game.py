"""Immutable, generalized k-in-a-row environment."""
from dataclasses import dataclass
@dataclass(frozen=True)
class State:
    size: int = 5
    k: int = 4
    board: tuple[int, ...] = ()
    player: int = 1
    last: int = -1
    def __post_init__(self):
        if not 2 <= self.k <= self.size:
            raise ValueError("Require 2 <= k <= size")
        if not self.board:
            object.__setattr__(self, "board", (0,) * self.size**2)
    def outcome(self):
        """Return winner (+1/-1), draw (0), or None."""
        if self.last >= 0:
            n = self.size
            r,c = divmod(self.last,n)
            p = self.board[self.last]
            for dr,dc in ((1,0),(0,1),(1,1),(1,-1)):
                count = 1
                for sign in (-1,1):
                    i,j = r+sign*dr,c+sign*dc
                    while 0<=i<n and 0<=j<n and self.board[i*n+j]==p:
                        count += 1
                        i += sign*dr
                        j += sign*dc
                if count >= self.k:
                    return p
        return None if 0 in self.board else 0
    def legal(self):
        return [i for i,x in enumerate(self.board) if x==0] if self.outcome() is None else []
    def play(self,a):
        if a not in self.legal():
            raise ValueError("Illegal move")
        b=list(self.board); b[a]=self.player
        return State(self.size,self.k,tuple(b),-self.player,a)
