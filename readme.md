# SSMs from Scratch: S4 and Mamba

Implementations of S4 and Mamba built from scratch while reading the original papers---

## S4 — Structured State Spaces

**Paper:** [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396) — Gu, Goel, Ré (2022)

The core insight of S4 is that a linear SSM — basically a continuous-time differential equation `x'(t) = Ax(t) + Bu(t)` — can be computed two ways: as a recurrence (like an RNN, efficient at inference) or as a convolution (parallelizable, efficient at training). The trick is efficiently computing the convolution kernel `K = [CB, CAB, CA²B, ...]` without naively doing L matrix multiplications.

**What's implemented:**
- Discrete SSM recurrence from scratch
- Convolution form, verified to match the recurrence output
- FFT-based convolution (with correct zero-padding)
- HiPPO matrix initialization
- Bilinear discretization (continuous A → discrete Ā)

**Key thing that clicked:** why diagonalizing A makes K cheap to compute, and why the HiPPO matrix can't be naively diagonalized (its eigenvector matrix has entries up to 2^(4N/3) — numerically catastrophic). S4's actual contribution is the NPLR decomposition that works around this.

**Known limitations of this implementation:** doesn't include the full DPLR/Cauchy kernel machinery from Section 3. That's the part that makes S4 actually efficient at scale — skipped intentionally to focus on the conceptual core before moving to Mamba.

---

## Mamba — Selective State Spaces

**Paper:** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) — Gu, Dao (2023)
Additionaly this github repo was used to impelment it https://github.com/state-spaces/mamba

S4 is an LTI model — same dynamics applied to every token regardless of content. This means it can solve tasks that only require time-awareness (fixed-offset copying) but fails on tasks requiring content-awareness (selective copying, induction heads). Mamba's fix is simple: make B, C, and Δ functions of the input. Now the model can choose what to remember.

The catch: input-dependent parameters break the convolution trick entirely, since K would be different at every position. Mamba handles this with a parallel scan instead.

**What's implemented:**
- Selective SSM with input-dependent B, C, Δ (projected from input via linear layers)
- ZOH discretization instead of bilinear
- Diagonal A initialized as `-(1, 2, ..., N)`, stored as log for stability
- Sequential recurrence (no hardware-aware parallel scan — that's a CUDA engineering problem, not a research one)
- Trained on the selective copying task from the paper

**Results:** loss decreases from ~2.3 (random) but convergence is slow with current hyperparameters. The mechanism is correct — the model is just small (d_state=16, d_embed=1) and the task requires the model to both identify relevant tokens and copy them to specific output positions.

**What I'd fix next:** proper multi-channel SSM (currently each token is projected to a scalar before the state update, losing most of the embedding information), larger d_state, and masking the loss to only the output positions rather than the full sequence.

---

## What I actually learned

The S4 → Mamba progression makes sense as a research story: start with a principled continuous-time model, make it computationally feasible via clever linear algebra (S4), then identify the fundamental limitation (LTI = content-blind) and fix it with the minimal possible change (make parameters input-dependent). The hardware-aware scan in Section 3.3 of the Mamba paper is real engineering work but it's downstream of the core idea.

The part I'd spend more time on: understanding *why* the HiPPO initialization works — that requires reading the original HiPPO paper, which I treated as a black box here.