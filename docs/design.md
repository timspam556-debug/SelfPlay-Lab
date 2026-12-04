# Technical design and interview guide

## Search

Each edge stores a prior P, visit count N and accumulated value W. Values
are expressed from the parent player's perspective. Selection maximizes
Q + c P sqrt(1 + sum N) / (1 + N), with Q = W / max(1,N).
A terminal node is scored exactly; a nonterminal leaf is evaluated by the
network. Backup negates value at each ply, because turns alternate.

A low-budget tree can miss a tactical refutation even with a high-quality
network. Exploration noise changes root priors during training only.

## Learning

The model predicts logits and a scalar value. Illegal actions are masked
before softmax. Policy loss is cross entropy against visit distributions;
value loss is MSE against the final game outcome. The agent is not trained
against oracle answers. The oracle is exclusively a measurement tool.

Rotations/reflections transform input, legal mask and target together.
Each iteration collects data from a fixed snapshot, then trains on a replay
buffer. Candidate promotion compares paired opening positions with swapped
colors against a champion; this is a screening heuristic, not a guarantee
of monotonic improvement.

## Native integration

C++ owns independent trees and advances one simulation per root in lockstep.
The evaluator callback groups the current nonterminal leaves into one batch.
This reduces Python overhead and neural inference calls without introducing
virtual loss or stale values within a tree. A C ABI avoids compiler-dependent
Python extension bindings. The reference implementation provides a
correctness oracle for the native backend.

## Evaluation

Exact minimax permits optimal-action accuracy on 3×3. Larger boards use
immediate win/block tests and paired games. Paired openings reduce
first-player bias; independent evaluation seeds reduce selection bias.
A fair performance claim needs both fixed simulation and fixed time
comparisons. Report negative and positive results, including uncertainty
and reproducibility constraints.

## Questions worth being able to answer

1. Why does the backup negate value every ply?
2. Why is visit count a training target rather than the single selected move?
3. Why do lower loss and stronger play sometimes disagree?
4. Why does batching independent trees preserve the search semantics?
5. Which operations still cross the Python/C++ boundary?
6. What precisely is saved in a resumable training checkpoint?
7. Why does testing at a different search budget expose weaknesses?
