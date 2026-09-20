# ZeRO, Tensor Parallelism and Expert Parallelism — A Worked Numerical Walkthrough

*Every forward activation, every backward gradient, every collective and every optimizer update, computed by hand on a model small enough to fit in your head.*

---

## Table of Contents

1. [How to Read This Report](#1-how-to-read-this-report)
2. [The Model and the Data](#2-the-model-and-the-data)
3. [ZeRO-1 (Data Parallel Only)](#3-zero-1-data-parallel-only)
4. [ZeRO-1 + Tensor Parallelism](#4-zero-1--tensor-parallelism)
5. [ZeRO-1 + TP + Expert Parallelism](#5-zero-1--tp--expert-parallelism)
6. [ZeRO-2 (Data Parallel Only)](#6-zero-2-data-parallel-only)
7. [ZeRO-2 + Tensor Parallelism](#7-zero-2--tensor-parallelism)
8. [ZeRO-2 + TP + Expert Parallelism](#8-zero-2--tp--expert-parallelism)
9. [ZeRO-3 / FSDP + Tensor Parallelism](#9-zero-3--fsdp--tensor-parallelism)
10. [ZeRO-3 / FSDP + TP + Expert Parallelism](#10-zero-3--fsdp--tp--expert-parallelism)
11. [Side-by-Side Comparison](#11-side-by-side-comparison)
12. [Practical Notes for Real Systems](#12-practical-notes-for-real-systems)
13. [Appendix: Verification Script](#13-appendix-verification-script)

---

## 1. How to Read This Report

The goal is to make the data flow of each sharding strategy concrete. Every configuration trains the **same model on the same data for one step**, and every configuration ends with **the same updated weights** (within rounding). What changes between configurations is *where* each number lives, *when* it is communicated, and *how much memory* each GPU needs.

**Conventions used throughout**

| Item | Choice |
|---|---|
| Hidden dimension | 1 (every weight is a scalar) |
| Sequence length | 2 tokens, causal attention |
| Vocabulary | `{A = 0, B = 1}` |
| Loss | Cross-entropy, mean over the 2 tokens of a sequence |
| Global loss | Mean over data-parallel replicas (so gradients are averaged, ×½) |
| Optimizer | SGD with momentum, `lr = 0.1`, `β = 0.9`, momentum starts at 0, so on step 1 `m = g` and `w ← w − 0.1·g` |
| Rounding | Values shown to 3 decimals; sums of rounded numbers may differ in the last digit |
| Notation | `AR` = all-reduce, `RS` = reduce-scatter, `AG` = all-gather, `A2A` = all-to-all |

SGD with momentum is used instead of Adam because it has a single optimizer state per parameter (`m`), which keeps the tables small. With Adam there are two states (`m`, `v`) plus, in mixed precision, an fp32 master copy — so the savings from sharding optimizer state are much larger in practice than they appear here.

**What each ZeRO stage shards across the data-parallel group**

| Stage | Optimizer state | Gradients | Parameters |
|---|---|---|---|
| DDP | replicated | replicated | replicated |
| ZeRO-1 | **sharded** | replicated | replicated |
| ZeRO-2 | **sharded** | **sharded** | replicated |
| ZeRO-3 / FSDP | **sharded** | **sharded** | **sharded** |

---

## 2. The Model and the Data

### 2.1 Architecture

A one-layer decoder-only transformer with hidden dimension 1:

```
ids ──► Embedding E ──► x
x   ──► Attention (q,k,v = wq·x, wk·x, wv·x; causal softmax; out-proj wo)
h   = x + attn(x)                        (residual)
y   = h + FFN(h)                         (residual)
      FFN(h) = w2 · relu(w1 · h)         (dense MLP)
          or = gate · Expert_e(h)        (MoE, top-1 router)
logits = y · U                           (LM head, one column per vocab entry)
L   = mean over tokens of CE(logits, target)
```

With sequence length 2 and causal masking, token 0 attends only to itself (`a0 = v0`), and token 1 attends to both tokens with softmax weights `p = softmax(q1·k0, q1·k1)`.

### 2.2 Three variants of the same model

The weights were chosen so that **all three variants produce identical forward activations up to the FFN** and, for the dense variants, identical outputs overall. This makes it easy to compare across sections.

**Variant 1 — DP-only model (Sections 3, 6).** 10 scalar parameters:

```
E_A  E_B  wq  wk  wv  wo  w1  w2  U_A  U_B
 1   .5   0   1   1   1   1   1   .5   −.5
```

**Variant 2 — TP-ready model (Sections 4, 7, 9).** The "wide" dimensions are split Megatron-style across 2 TP ranks: 2 attention heads (one per rank), MLP intermediate size 2, vocabulary 2. Hidden size stays 1.

```
                   TP0 owns       TP1 owns       split type
embedding (vocab)  E_A = 1        E_B = .5       vocab-parallel
attn head          wq=0 wk=1      wq=0 wk=1      column-parallel (by head)
                   wv=1           wv=2
attn out-proj      wo = .5        wo = .25       row-parallel
MLP up             w1 = 1         w1 = 2         column-parallel
MLP down           w2 = .5        w2 = .25       row-parallel
LM head (vocab)    U_A = .5       U_B = −.5      vocab-parallel
```

Head 0 contributes `.5·v` and head 1 contributes `.25·(2v) = .5·v`, so the attention output equals Variant 1's `wo·a` with `wo = 1`. Likewise the MLP gives `.5·h + .25·(2h) = h`, equal to Variant 1's `w2·relu(w1·h)` with `w1 = w2 = 1`. Forward activations are therefore identical to Variant 1.

**Variant 3 — MoE model (Sections 5, 8, 10).** The MLP is replaced by 2 experts and a top-1 router. Attention, embedding and head are as in Variant 2.

```
router (replicated):  logit_e = r_e · h + b_e     r = [1, 0]   b = [0, 1.5]
                      gate = softmax(logits)[selected expert]

                 TP0 shard          TP1 shard          expert output
Expert 0         w1=1   w2=.5       w1=2   w2=.25      = h
Expert 1         w1=1   w2=.25      w1=1   w2=.25      = .5·h
```

The router bias sends tokens with `h > 1.5` to Expert 0 and the rest to Expert 1. MoE output is `y = h + gate · Expert(h)`, so the router receives a gradient through `gate`.

### 2.3 The data

Two data-parallel replicas, each with one sequence of 2 tokens, trained on next-token prediction:

```
replica 0:  input [A, B]  →  target [B, A]
replica 1:  input [B, B]  →  target [B, A]
```

### 2.4 Cluster layouts

**DP only (Sections 3, 6):** 2 GPUs, `GPU0 = replica 0`, `GPU1 = replica 1`.

**DP × TP and DP × TP × EP (Sections 4, 5, 7–10):** 4 GPUs.

```
               TP rank 0     TP rank 1
DP rank 0:       GPU0          GPU1        ← replica 0, data [A,B]
DP rank 1:       GPU2          GPU3        ← replica 1, data [B,B]

TP groups:     {0,1}  {2,3}   same tokens, different weight shards
DP groups:     {0,2}  {1,3}   same weight shard, different tokens
EP groups:     {0,2}  {1,3}   (MoE only) Expert 0 on DP0, Expert 1 on DP1
```

---
## 3. ZeRO-1 (Data Parallel Only)

ZeRO-1 shards **only the optimizer state**. Parameters and gradients stay fully replicated on every data-parallel rank. After backward, gradients are reduce-scattered so each rank receives the averaged gradient for the slice it owns; each rank updates only that slice; and an all-gather redistributes the updated parameters.

This section builds up in three steps: a 4-value warm-up, a single transformer block, and finally the full end-to-end model that the rest of the report uses.

### 3.1 Warm-up: four weights, a dot product

**Setup.** 2 GPUs, `w = [1, 2, 3, 4]`, loss `L = w · x` (so `dL/dw = x`), SGD momentum with `lr = 0.1`.

```
            w = [1, 2, 3, 4]     (replicated on both GPUs)
optimizer-state ownership:
  GPU0 owns m[0:2]          GPU1 owns m[2:4]
```

**Forward (each GPU uses its own data)**
```
GPU0: x0 = [1, 2, 0, 1]      GPU1: x1 = [3, 0, 2, 1]
      L0 = 1+4+0+4 = 9             L1 = 3+0+6+4 = 13
```

**Backward (full local gradients)**
```
GPU0: g0 = x0 = [1, 2, 0, 1]
GPU1: g1 = x1 = [3, 0, 2, 1]
```

**Reduce-scatter (average; each GPU keeps its slice)**
```
avg = ([1,2,0,1] + [3,0,2,1]) / 2 = [2, 1, 1, 1]
GPU0 gets g[0:2] = [2, 1]    GPU1 gets g[2:4] = [1, 1]
```

**Optimizer step (owned slice only)**
```
GPU0:                           GPU1:
 m = 0.9·[0,0] + [2,1] = [2,1]   m = 0.9·[0,0] + [1,1] = [1,1]
 w = [1,2] − 0.1·[2,1]           w = [3,4] − 0.1·[1,1]
   = [0.8, 1.9]                    = [2.9, 3.9]
```

**All-gather parameters**
```
GPU0: w = [0.8, 1.9, 2.9, 3.9]
GPU1: w = [0.8, 1.9, 2.9, 3.9]
```

**Memory (values per GPU)**
```
          params  grads  momentum  total
DDP         4      4       4        12
ZeRO-1      4      4       2        10
```

### 3.2 One transformer block (6 parameters)

**Setup.** Hidden dim 1, one head, causal attention, ReLU MLP, residuals, `L = y0 + y1`, `lr = 0.01`.

```
q,k,v = wq·x, wk·x, wv·x
a     = causal_softmax(q·k) @ v
h     = x + wo·a
y     = h + w2·relu(w1·h)

params = [wq, wk, wv, wo, w1, w2] = [0, 1, 1, 1, 1, 1]   (replicated)
ZeRO-1 ownership:  GPU0 → m[wq, wk, wv]    GPU1 → m[wo, w1, w2]
```

**Forward**
```
                  GPU0: x = [1, 3]     GPU1: x = [2, 2]
v = wv·x          [1, 3]               [2, 2]
tok0 (self only)  a0 = 1               a0 = 2
tok1 scores       q1 = 0 → [0, 0]      [0, 0]
p                 [.5, .5]             [.5, .5]
a1 = p·v          2                    2
h = x + a         [2, 5]               [4, 4]
y = h + relu(h)   [4, 10]              [8, 8]
L                 14                   16
```

**Backward**
```
                          GPU0                    GPU1
dL/dy                     [1, 1]                  [1, 1]
dh = 1 + w1·w2            [2, 2]                  [2, 2]
dw2 = Σ relu(w1·h)        2 + 5 = 7               4 + 4 = 8
dw1 = Σ w2·h·dL/dy        7                       8
dwo = Σ dh·a              2·1 + 2·2 = 6           2·2 + 2·2 = 8
da = dh·wo                [2, 2]                  [2, 2]
dwv = da0·x0 + da1·(p·x)  2·1 + 2·2 = 6           2·2 + 2·2 = 8
dp = da1·v                [2, 6]                  [4, 4]
ds = p·(dp − p·dp)        [−1, 1]                 [0, 0]
dq1 = ds·k                −1·1 + 1·3 = 2          0
dwq = dq1·x1              6                       0
dk = ds·q1                [0, 0]                  [0, 0]
dwk                       0                       0

local grads [wq wk wv wo w1 w2]:
  GPU0  [6, 0, 6, 6, 7, 7]
  GPU1  [0, 0, 8, 8, 8, 8]
```

**Reduce-scatter**
```
avg = [3, 0, 7, 7, 7.5, 7.5]
GPU0 keeps [3, 0, 7] (wq,wk,wv)    GPU1 keeps [7, 7.5, 7.5] (wo,w1,w2)
```

**Optimizer step (`lr = 0.01`, `m = g`)**
```
GPU0:  m = [3, 0, 7]         w = [0,1,1] − .01·m = [−0.03, 1, 0.93]
GPU1:  m = [7, 7.5, 7.5]     w = [1,1,1] − .01·m = [0.93, 0.925, 0.925]
```

**All-gather**
```
both GPUs: [wq, wk, wv, wo, w1, w2] = [−0.03, 1, 0.93, 0.93, 0.925, 0.925]
```

**Memory**
```
          params  grads  momentum  total
DDP         6      6       6        18
ZeRO-1      6      6       3        15
```

### 3.3 End to end: tokens → loss → gradients → update

This is the model (Variant 1) used everywhere else in the report.

**Setup**
```
flat buffer:  [E_A  E_B  wq  wk  wv | wo  w1  w2  U_A  U_B]
init:         [ 1   .5   0   1   1  |  1   1   1  .5   −.5]
               └──── GPU0 owns m ──┘   └──── GPU1 owns m ───┘
params + grads replicated on both GPUs; momentum sharded

GPU0: input [A, B] → target [B, A]
GPU1: input [B, B] → target [B, A]
```

**Forward**
```
                        GPU0                  GPU1
embed x = E[ids]        [1, .5]               [.5, .5]
q = wq·x                [0, 0]                [0, 0]
k = wk·x                [1, .5]               [.5, .5]
v = wv·x                [1, .5]               [.5, .5]
tok1 scores q1·k        [0, 0]                [0, 0]
p = softmax             [.5, .5]              [.5, .5]
a = [v0, p·v]           [1, .75]              [.5, .5]
h = x + wo·a            [2, 1.25]             [1, 1]
u = w1·h                [2, 1.25]             [1, 1]
y = h + w2·relu(u)      [4, 2.5]              [2, 2]
logits tok0 [A, B]      [2, −2]               [1, −1]
logits tok1 [A, B]      [1.25, −1.25]         [1, −1]
probs tok0              [.982, .018]          [.881, .119]
probs tok1              [.924, .076]          [.881, .119]
loss tok0 (tgt B)       4.018                 2.127
loss tok1 (tgt A)       .079                  .127
L (mean)                2.049                 1.127
```

**Backward**
```
                          GPU0                    GPU1
dlogits = (p − 1hot)/2
  tok0                    [.491, −.491]           [.440, −.440]
  tok1                    [−.038, .038]           [−.060, .060]
dU = Σ dlogits·y          [1.869, −1.869]         [.762, −.762]
dy = dlogits·U            [.491, −.038]           [.440, −.060]
── MLP ──
dw2 = Σ dy·relu(u)        .491·2 − .038·1.25      .440·1 − .060·1
                          = .935                  = .381
du = dy·w2                [.491, −.038]           [.440, −.060]
dw1 = Σ du·h              .935                    .381
dh = dy + du·w1           [.982, −.076]           [.881, −.119]
── attention ──
dwo = Σ dh·a              .982·1 − .076·.75       .881·.5 − .119·.5
                          = .925                  = .381
da = dh·wo                [.982, −.076]           [.881, −.119]
dv = [da0 + p0·da1,       [.944, −.038]           [.821, −.060]
      p1·da1]
dp = da1·v                [−.076, −.038]          [−.060, −.060]
ds = p·(dp − p·dp)        [−.009, .009]           [0, 0]
dq1 = ds·k                −.005                   0
dk = ds·q1                [0, 0]                  [0, 0]
dwv = Σ dv·x              .925                    .381
dwq = dq1·x1              −.002                   0
dwk                       0                       0
dx = dh + dv·wv + ...     [1.926, −.114]          [1.702, −.179]
── embedding ──
dE_A (tokens that are A)  1.926 (tok0)            0
dE_B (tokens that are B)  −.114 (tok1)            1.702 − .179 = 1.523

local grads:
        E_A    E_B    wq    wk   wv    wo    w1    w2    U_A    U_B
GPU0  [1.926 −.114 −.002   0  .925  .925  .935  .935  1.869 −1.869]
GPU1  [ 0    1.523   0     0  .381  .381  .381  .381   .762  −.762]
```

Two details worth noticing. `dE_A = 0` on GPU1 because token A never appeared in its input. `dwk = 0` everywhere, and `dwq` is tiny, because `wq = 0` makes the attention scores constant.

**Reduce-scatter**
```
avg = [.963 .705 −.001 0 .653 | .653 .658 .658 1.315 −1.315]
       └──── GPU0 keeps ─────┘  └──────── GPU1 keeps ───────┘
```

**Optimizer step (`lr = 0.1`, `m = g`)**
```
GPU0 (E_A E_B wq wk wv):
  m = [.963  .705  −.001  0  .653]           ← stored only here
  w = [1  .5  0  1  1] − .1·m
    = [.904  .430  .0001  1  .935]

GPU1 (wo w1 w2 U_A U_B):
  m = [.653  .658  .658  1.315  −1.315]      ← stored only here
  w = [1  1  1  .5  −.5] − .1·m
    = [.935  .934  .934  .368  −.368]
```

**All-gather**
```
both GPUs: [.904 .430 .0001 1 .935 .935 .934 .934 .368 −.368]
```

**Timeline**
```
       compute               comm
GPU:  [fwd]──[bwd]─────────────[opt]
               └─ reduce-scatter ─┘  └─ all-gather ─┘
              (bucketed, overlaps      (before next fwd)
               with bwd, last layer
               first)
```

**Memory**
```
          params  grads  momentum  total
DDP         10     10      10       30
ZeRO-1      10     10       5       25
```

The math is identical to single-GPU training on both sequences. ZeRO-1 only changes where optimizer state lives and which rank updates which slice.

---
## 4. ZeRO-1 + Tensor Parallelism

Tensor parallelism splits the *wide* dimensions of each layer across GPUs that see the **same tokens**. ZeRO-1 then shards the optimizer state of each TP shard across the GPUs that hold **the same TP shard but different data**. Because TP shards are disjoint, each ZeRO instance only ever sees its own shard, and the two compose cleanly.

### 4.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    ids [A,B] → tgt [B,A]
DP1:        GPU2    GPU3    ids [B,B] → tgt [B,A]

TP groups {0,1} {2,3}  → split weights, TP collectives
DP groups {0,2} {1,3}  → ZeRO sharding, DP collectives

each TP shard's flat buffer (8 values):
        [ E   wq  wk  wv | wo   w1  w2   U  ]
TP0:    [ 1   0   1   1  | .5   1   .5   .5 ]
TP1:    [ .5  0   1   2  | .25  2   .25 −.5 ]
          └─ DP0 owns m ┘  └─ DP1 owns m ──┘
params + grads replicated across DP; momentum sharded
```

### 4.2 Megatron-style layer splits

| Layer | Split | Forward comm | Backward comm |
|---|---|---|---|
| Embedding | vocab-parallel (each rank owns rows) | AR of partial lookups | none (each rank updates its rows) |
| Q/K/V | column-parallel (one head per rank) | none | AR of input grad `dx` |
| Attention out-proj `wo` | row-parallel | AR of partial outputs | none |
| MLP up `w1` | column-parallel | none | AR of input grad `dh` |
| MLP down `w2` | row-parallel | AR of partial outputs | none |
| LM head `U` | vocab-parallel (each rank owns logits columns) | AR of max, Σexp, target logit (tiny) | AR of `dy` |

### 4.3 Forward

**Forward — replica 0 (GPU0 | GPU1)**
```
                     GPU0 (TP0)          GPU1 (TP1)
embed partial        [1, 0]              [0, .5]        (0 if vocab row not mine)
  ── TP AR ──→ x = [1, .5]
q = wq·x             [0, 0]              [0, 0]
k = wk·x             [1, .5]             [1, .5]
v = wv·x             [1, .5]             [2, 1]
tok1 scores q1·k     [0, 0]              [0, 0]
p = softmax          [.5, .5]            [.5, .5]
a = [v0, p·v]        [1, .75]            [2, 1.5]
o = wo·a (partial)   [.5, .375]          [.5, .375]
  ── TP AR ──→ attn = [1, .75]
h = x + attn         [2, 1.25]           [2, 1.25]      (replicated)
u = w1·h             [2, 1.25]           [4, 2.5]
relu(u)              [2, 1.25]           [4, 2.5]
w2·relu (partial)    [1, .625]           [1, .625]
  ── TP AR ──→ mlp = [2, 1.25]
y = h + mlp          [4, 2.5]            [4, 2.5]
local logits z       z_A = [2, 1.25]     z_B = [−2, −1.25]
vocab-parallel CE:
  ── TP AR max ──→   tok0 2              tok1 1.25
  ── TP AR Σexp ──→  tok0 1 + .018 = 1.018    tok1 1 + .082 = 1.082
  ── TP AR target ─→ tok0 z_B = −2 (from GPU1)    tok1 z_A = 1.25 (from GPU0)
  loss/tok           tok0 4.018          tok1 .079
L = 2.049
probs                p_A = [.982, .924]  p_B = [.018, .076]
```

**Forward — replica 1 (GPU2 | GPU3)**
```
                     GPU2 (TP0)          GPU3 (TP1)
embed partial        [0, 0]              [.5, .5]
  ── TP AR ──→ x = [.5, .5]
q = wq·x             [0, 0]              [0, 0]
k = wk·x             [.5, .5]            [.5, .5]
v = wv·x             [.5, .5]            [1, 1]
p                    [.5, .5]            [.5, .5]
a                    [.5, .5]            [1, 1]
o = wo·a             [.25, .25]          [.25, .25]
  ── TP AR ──→ attn = [.5, .5]
h                    [1, 1]              [1, 1]
u = w1·h             [1, 1]              [2, 2]
w2·relu              [.5, .5]            [.5, .5]
  ── TP AR ──→ mlp = [1, 1]
y                    [2, 2]              [2, 2]
local logits         z_A = [1, 1]        z_B = [−1, −1]
CE: max [1, 1], Σexp 1.135 each
  loss/tok           tok0 (B) 2.127      tok1 (A) .127
L = 1.127
probs                p_A = [.881, .881]  p_B = [.119, .119]
```

### 4.4 Backward

**Backward — replica 0 (GPU0 | GPU1)**
```
                       GPU0 (TP0)                GPU1 (TP1)
dz = (p − 1hot)/2      [.491, −.038]             [−.491, .038]
dU = Σ dz·y            .491·4 − .038·2.5 = 1.869 −1.869
dy partial = dz·U      [.245, −.019]             [.245, −.019]
  ── TP AR ──→ dy = [.491, −.038]
── MLP ──
dw2 = Σ dy·relu(u)     .491·2 − .038·1.25 = .935 .491·4 − .038·2.5 = 1.869
du = dy·w2             [.245, −.019]             [.123, −.009]
dw1 = Σ du·h           .467                      .234
dh partial = du·w1     [.245, −.019]             [.245, −.019]
  ── TP AR + residual ──→ dh = dy + [.491, −.038] = [.982, −.076]
── attention ──
dwo = Σ dh·a           .982·1 − .076·.75 = .925  .982·2 − .076·1.5 = 1.850
da = dh·wo             [.491, −.038]             [.245, −.019]
dv = [da0+p0·da1,      [.472, −.019]             [.236, −.009]
      p1·da1]
dp = da1·v             [−.038, −.019]            [−.038, −.019]
ds = p·(dp − p·dp)     [−.005, .005]             [−.005, .005]
dq1 = ds·k             −.002                     −.002
dk = ds·q1             [0, 0]                    [0, 0]
dwv = Σ dv·x           .472 − .019·.5 = .463     .231
dwq = dq1·x1           −.001                     −.001
dwk                    0                         0
dx partial             [.472, −.019]             [.472, −.019]
  = dv·wv + dq·wq + dk·wk
  ── TP AR + residual ──→ dx = dh + [.944, −.038] = [1.926, −.114]
── embedding (vocab-parallel, no comm) ──
dE = Σ dx for my ids   E_A ← tok0: 1.926         E_B ← tok1: −.114
```

**Backward — replica 1 (GPU2 | GPU3)**
```
                       GPU2 (TP0)                GPU3 (TP1)
dz                     [.440, −.060]             [−.440, .060]
dU                     .440·2 − .060·2 = .762    −.762
dy partial             [.220, −.030]             [.220, −.030]
  ── TP AR ──→ dy = [.440, −.060]
dw2                    .381                      .762
du = dy·w2             [.220, −.030]             [.110, −.015]
dw1                    .190                      .095
dh partial             [.220, −.030]             [.220, −.030]
  ── TP AR + residual ──→ dh = [.881, −.119]
dwo = Σ dh·a           .881·.5 − .119·.5 = .381  .762
da                     [.440, −.060]             [.220, −.030]
dv                     [.411, −.030]             [.205, −.015]
dp = da1·v             [−.030, −.030]            [−.030, −.030]
ds                     [0, 0]  (equal v's)       [0, 0]
dwv                    .190                      .095
dwq, dwk               0, 0                      0, 0
dx partial             [.411, −.030]             [.411, −.030]
  ── TP AR + residual ──→ dx = [.881, −.119] + [.821, −.060] = [1.702, −.179]
dE                     E_A: 0 (no A tokens)      E_B ← tok0,tok1: 1.702 − .179 = 1.523
```

**Local gradients after backward (exact for each TP shard)**
```
         E      wq     wk   wv    wo     w1    w2     U
GPU0  [1.926  −.001   0   .463  .925   .467  .935  1.869]   dp0 tp0
GPU1  [−.114  −.001   0   .231  1.850  .234  1.869 −1.869]  dp0 tp1
GPU2  [ 0      0      0   .190  .381   .190  .381   .762]   dp1 tp0
GPU3  [1.523   0      0   .095  .762   .095  .762  −.762]   dp1 tp1
```

### 4.5 Reduce-scatter within each DP group

```
DP group {GPU0, GPU2} (TP0 shard):
 avg = [.963  −.0006  0  .327 | .653  .329  .658  1.315]
        └──── GPU0 keeps ────┘  └──── GPU2 keeps ──────┘

DP group {GPU1, GPU3} (TP1 shard):
 avg = [.705  −.0006  0  .163 | 1.306  .164  1.315  −1.315]
        └──── GPU1 keeps ────┘  └──── GPU3 keeps ─────────┘
```

### 4.6 Optimizer step (`lr = 0.1`, `m = g`)

```
GPU0  [E wq wk wv]   TP0  [1  0  1  1]      m = [.963 −.0006 0 .327]      → [.904  .0001  1  .967]
GPU1  [E wq wk wv]   TP1  [.5 0  1  2]      m = [.705 −.0006 0 .163]      → [.430  .0001  1  1.984]
GPU2  [wo w1 w2 U]   TP0  [.5 1  .5 .5]     m = [.653 .329 .658 1.315]    → [.435  .967  .434  .368]
GPU3  [wo w1 w2 U]   TP1  [.25 2 .25 −.5]   m = [1.306 .164 1.315 −1.315] → [.119  1.984 .118  −.368]

each GPU holds momentum for 4 of 16 model parameters
```

### 4.7 All-gather within each DP group

```
GPU0, GPU2 (TP0): [.904 .0001 1 .967 | .435 .967 .434 .368]
GPU1, GPU3 (TP1): [.430 .0001 1 1.984 | .119 1.984 .118 −.368]
```

Check against Section 3.3: in Variant 1 the updated embedding is `[E_A, E_B] = [.904, .430]`, exactly what TP0 and TP1 hold here.

### 4.8 Communication per iteration

```
phase     group  op              where
fwd       TP     AR ×3           embed, attn-out, mlp-out
fwd       TP     AR ×3           CE (max, Σexp, target logit) — tiny
bwd       TP     AR ×3           dy, dh, dx (before column-parallel inputs)
bwd→opt   DP     reduce-scatter  grads (overlaps bwd)
opt→fwd   DP     all-gather      updated params
```

TP communication is on the critical path of every layer, so it is kept inside a node (NVLink). DP/ZeRO communication happens once per step and overlaps with backward, so it can span nodes.

### 4.9 Memory per GPU

```
                 params  grads  momentum
no parallelism     16     16      16
DP only            16     16      16
DP + ZeRO-1        16     16       8
TP2 + ZeRO-1        8      8       4
```

---

## 5. ZeRO-1 + TP + Expert Parallelism

Expert parallelism turns the MLP into a Mixture-of-Experts layer and places different experts on different data-parallel ranks. Tokens travel to their expert through an **all-to-all** and come back through a second all-to-all. Attention, embedding, LM head, TP and ZeRO-1 are unchanged.

The key new concept is **expert-DP**: an expert's parameters are replicated across `DP / EP` ranks. Here `DP = EP = 2`, so expert-DP = 1. Each expert exists on exactly one DP rank, so expert gradients need **no data-parallel reduction** and ZeRO has nothing to shard them across.

### 5.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    data [A,B]   hosts Expert 0
DP1:        GPU2    GPU3    data [B,B]   hosts Expert 1

TP groups:      {0,1} {2,3}   split weights, same tokens
DP/EP groups:   {0,2} {1,3}   dense: same weights; MoE: different experts

DENSE params (TP-sharded, DP-replicated), flat buffer per TP shard (10):
        [ E   wq  wk  wv  wo  | U    r0  r1  b0  b1  ]
TP0:    [ 1   0   1   1   .5  | .5   1   0   0   1.5 ]
TP1:    [ .5  0   1   2   .25 | −.5  1   0   0   1.5 ]
          └── DP0 owns m ───┘  └──── DP1 owns m ────┘
router (r, b) replicated on all 4 GPUs: logit_e = r_e·h + b_e

EXPERT params (TP-sharded, EP-sharded, NOT DP-replicated):
            TP0 shard       TP1 shard       output
Expert 0    w1=1  w2=.5     w1=2  w2=.25    = h      (GPU0, GPU1)
Expert 1    w1=1  w2=.25    w1=1  w2=.25    = .5·h   (GPU2, GPU3)
experts keep full momentum on their host GPU (expert-DP = 1)
```

### 5.2 Forward

**Forward — embedding and attention (TP, identical values to the dense model)**
```
                     rep0: GPU0 | GPU1           rep1: GPU2 | GPU3
embed partial        [1, 0]   | [0, .5]          [0, 0]    | [.5, .5]
  ── TP AR ──→       x = [1, .5]                 x = [.5, .5]
q = wq·x             [0, 0]   | [0, 0]           [0, 0]    | [0, 0]
k = wk·x             [1, .5]  | [1, .5]          [.5, .5]  | [.5, .5]
v = wv·x             [1, .5]  | [2, 1]           [.5, .5]  | [1, 1]
p                    [.5, .5] | [.5, .5]         [.5, .5]  | [.5, .5]
a = [v0, p·v]        [1, .75] | [2, 1.5]         [.5, .5]  | [1, 1]
o = wo·a             [.5, .375] | [.5, .375]     [.25, .25] | [.25, .25]
  ── TP AR ──→       attn = [1, .75]             attn = [.5, .5]
h = x + attn         [2, 1.25]                   [1, 1]

tokens:  t0, t1 (replica 0)      t2, t3 (replica 1)
```

**Forward — router (local; computed identically on both TP ranks)**
```
tok  h      logits = r·h + b    probs [E0, E1]    → expert   gate
t0   2      [2, 1.5]            [.622, .378]      → E0       .622
t1   1.25   [1.25, 1.5]         [.438, .562]      → E1       .562
t2   1      [1, 1.5]            [.378, .622]      → E1       .622
t3   1      [1, 1.5]            [.378, .622]      → E1       .622
```

**Forward — dispatch all-to-all (EP groups {0,2} and {1,3})**
```
before:  GPU0/1: [t0, t1]          GPU2/3: [t2, t3]
GPU0 → GPU2: t1 (h = 1.25)         GPU2 → GPU0: nothing
GPU1 → GPU3: t1 (h = 1.25)         GPU3 → GPU1: nothing
after:   E0 hosts (GPU0/1): [t0]   E1 hosts (GPU2/3): [t1, t2, t3]   ← imbalanced load
```

**Forward — experts (TP inside each expert)**
```
Expert 0, token t0 (h = 2):
                     GPU0 (w1=1, w2=.5)    GPU1 (w1=2, w2=.25)
  u = w1·h           2                     4
  relu(u)            2                     4
  w2·relu (partial)  1                     1
    ── TP AR {0,1} ──→ out_t0 = 2

Expert 1, tokens t1, t2, t3 (h = [1.25, 1, 1]):
                     GPU2 (w1=1, w2=.25)   GPU3 (w1=1, w2=.25)
  u = w1·h           [1.25, 1, 1]          [1.25, 1, 1]
  w2·relu (partial)  [.3125, .25, .25]     [.3125, .25, .25]
    ── TP AR {2,3} ──→ out = [.625, .5, .5]
```

**Forward — combine all-to-all, then gated residual**
```
GPU2 → GPU0: out_t1 = .625         GPU3 → GPU1: out_t1 = .625

y = h + gate·out
  t0:  2    + .622·2    = 3.245
  t1:  1.25 + .562·.625 = 1.601
  t2:  1    + .622·.5   = 1.311
  t3:  1    + .622·.5   = 1.311
```

**Forward — LM head and CE (vocab-parallel TP)**
```
replica 0:           GPU0 z_A             GPU1 z_B
  logits             [1.622, .801]        [−1.622, −.801]
  TP AR max          tok0 1.622           tok1 .801
  TP AR Σexp         tok0 1.039           tok1 1.202
  loss/tok           tok0 (B) 3.283       tok1 (A) .184
  L = 1.733          p_A = [.962, .832]   p_B = [.038, .168]

replica 1:           GPU2 z_A             GPU3 z_B
  logits             [.656, .656]         [−.656, −.656]
  TP AR Σexp         1.270 each
  loss/tok           tok0 (B) 1.550       tok1 (A) .239
  L = .894           p_A = [.788, .788]   p_B = [.212, .212]

global loss = (1.733 + .894)/2 = 1.313
```

### 5.3 Backward

**Backward — LM head (per replica)**
```
                     replica 0                     replica 1
dz TP0 (A column)    [.481, −.084]                 [.394, −.106]
dz TP1 (B column)    [−.481, .084]                 [−.394, .106]
dU_A = Σ dz·y        .481·3.245 − .084·1.601       .394·1.311 − .106·1.311
                     = 1.427                       = .377
dU_B                 −1.427                        −.377
dy partial = dz·U    [.241, −.042] on each TP rank [.197, −.053] on each TP rank
  ── TP AR ──→       dy: t0 .481   t1 −.084        dy: t2 .394   t3 −.106
```

**Backward — MoE on the token owner (local)**
```
tok   d_out = dy·gate      d_gate = dy·out
t0    .481·.622 = .300     .481·2     = .962
t1   −.084·.562 = −.047   −.084·.625  = −.052
t2    .394·.622 = .245     .394·.5    = .197
t3   −.106·.622 = −.066   −.106·.5    = −.053
```

**Backward — router (softmax: `dlogit_j = p_j·(1[j = sel] − p_sel)·d_gate`, then `dh_router = dlogit·r`)**
```
tok   dlogit [E0, E1]     dh_router (r = [1, 0])
t0    [.226, −.226]       .226
t1    [.013, −.013]       .013
t2    [−.046, .046]       −.046
t3    [.013, −.013]       .013

router grads (dr = Σ dlogit·h, db = Σ dlogit):
                 dr0     dr1     db0     db1
  replica 0     .469   −.469    .239   −.239     (GPU0 and GPU1 identical)
  replica 1    −.034    .034   −.034    .034     (GPU2 and GPU3 identical)
```

**Backward — dispatch-grads all-to-all (EP)**
```
GPU0 → GPU2: d_out_t1 = −.047      GPU1 → GPU3: d_out_t1 = −.047
```

**Backward — experts (on the host GPUs)**
```
Expert 0, t0 (d_out = .300, h = 2):
                       GPU0 (w1=1, w2=.5)    GPU1 (w1=2, w2=.25)
  dw2 = d_out·relu(u)  .300·2 = .599         .300·4 = 1.198
  du = d_out·w2        .150                  .075
  dw1 = du·h           .300                  .150
  dh partial = du·w1   .150                  .150
    ── TP AR {0,1} ──→ dh_exp_t0 = .300

Expert 1, t1 t2 t3 (d_out = [−.047, .245, −.066], h = [1.25, 1, 1]):
                       GPU2 (w1=1, w2=.25)          GPU3 (identical)
  dw2 = Σ d_out·relu   −.059 + .245 − .066 = .120
  du = d_out·w2        [−.012, .061, −.017]
  dw1 = Σ du·h         −.015 + .061 − .017 = .030
  dh partial = du·w1   [−.012, .061, −.017]
    ── TP AR {2,3} ──→ dh_exp = [−.024, .123, −.033]
```

**Backward — combine-grads all-to-all (EP)**
```
GPU2 → GPU0: dh_exp_t1 = −.024     GPU3 → GPU1: dh_exp_t1 = −.024
```

**Backward — total dh (local)**
```
dh = dy + dh_exp + dh_router
  t0:   .481 + .300 + .226 = 1.007
  t1:  −.084 − .024 + .013 = −.095
  t2:   .394 + .123 − .046 = .470
  t3:  −.106 − .033 + .013 = −.127
```

**Backward — attention, replica 0 (dh = [1.007, −.095])**
```
                     GPU0 (TP0)                 GPU1 (TP1)
dwo = Σ dh·a         1.007 − .095·.75 = .936    2.014 − .095·1.5 = 1.872
da = dh·wo           [.504, −.047]              [.252, −.024]
dv                   [.480, −.024]              [.240, −.012]
dp = da1·v           [−.047, −.024]             [−.047, −.024]
ds                   [−.006, .006]              [−.006, .006]
dq1                  −.003                      −.003
dwv                  .468                       .234
dwq, dwk             −.0015, 0                  −.0015, 0
dx partial           [.480, −.024]              [.480, −.024]
  ── TP AR + residual ──→ dx = [1.007, −.095] + [.960, −.047] = [1.967, −.142]
dE                   E_A ← t0: 1.967            E_B ← t1: −.142
```

**Backward — attention, replica 1 (dh = [.470, −.127])**
```
                     GPU2 (TP0)                 GPU3 (TP1)
dwo                  .470·.5 − .127·.5 = .172   .344
da                   [.235, −.063]              [.118, −.032]
dv                   [.203, −.032]              [.102, −.016]
dp                   [−.032, −.032]             [−.032, −.032]
ds                   [0, 0]                     [0, 0]
dwv                  .086                       .043
dwq, dwk             0, 0                       0, 0
dx partial           [.203, −.032]              [.203, −.032]
  ── TP AR + residual ──→ dx = [.470, −.127] + [.407, −.063] = [.877, −.190]
dE                   E_A: 0                     E_B ← t2, t3: .687
```

**Gradients after backward**
```
DENSE, local per replica (grads of that replica's loss):
         E      wq     wk   wv    wo     U      r0     r1     b0     b1
GPU0  [1.967  −.0015  0   .468  .936   1.427 | .469  −.469   .239  −.239]
GPU2  [ 0      0      0   .086  .172    .377 |−.034   .034  −.034   .034]
GPU1  [−.142  −.0015  0   .234  1.872 −1.427 | .469  −.469   .239  −.239]
GPU3  [ .687   0      0   .043  .344  −.377  |−.034   .034  −.034   .034]

EXPERTS, already complete (every token that used the expert came to it):
                 dw1 raw → ×½     dw2 raw → ×½     tokens
GPU0  E0 tp0     .300 → .150      .599 → .300      t0 (replica 0)
GPU1  E0 tp1     .150 → .075      1.198 → .599     t0 (replica 0)
GPU2  E1 tp0     .030 → .015      .120 → .060      t1 (replica 0) + t2, t3 (replica 1)
GPU3  E1 tp1     .030 → .015      .120 → .060      same
```

Expert 1's gradient already mixes both replicas' data: `t1` arrived from replica 0 through the all-to-all. The ×½ is the same 1/DP loss scaling that dense parameters get from averaging; in practice frameworks pre-divide the loss by DP, with the same result.

### 5.4 Gradient synchronization

```
DENSE: reduce-scatter within DP group
 {0,2}  avg = [.983 −.0008 0 .277 .554 | .902 .217 −.217 .103 −.103]
               └──── GPU0 keeps ──────┘  └────── GPU2 keeps ───────┘
 {1,3}  avg = [.273 −.0008 0 .139 1.108 | −.902 .217 −.217 .103 −.103]
               └──── GPU1 keeps ───────┘  └────── GPU3 keeps ────────┘

EXPERTS: nothing to synchronize.
```

### 5.5 Optimizer step (`lr = 0.1`, `m = g`)

```
DENSE (sharded):
GPU0  E wq wk wv wo   [1 0 1 1 .5]        → [.902  .0001  1  .972  .445]
GPU1  E wq wk wv wo   [.5 0 1 2 .25]      → [.473  .0001  1  1.986 .139]
GPU2  U r0 r1 b0 b1   [.5 1 0 0 1.5]      → [.410  .978  .022  −.010  1.510]
GPU3  U r0 r1 b0 b1   [−.5 1 0 0 1.5]     → [−.410 .978  .022  −.010  1.510]

EXPERTS (local, full state):
GPU0  E0 tp0  w1  1 → .985     w2  .5  → .470
GPU1  E0 tp1  w1  2 → 1.993    w2  .25 → .190
GPU2  E1 tp0  w1  1 → .9985    w2  .25 → .244
GPU3  E1 tp1  w1  1 → .9985    w2  .25 → .244
```

The router is replicated across TP, so GPU2 and GPU3 compute the same router update.

### 5.6 All-gather (dense only)

```
{0,2} TP0 dense: [.902 .0001 1 .972 .445 | .410 .978 .022 −.010 1.510]
{1,3} TP1 dense: [.473 .0001 1 1.986 .139 | −.410 .978 .022 −.010 1.510]
experts: already in place
```

### 5.7 Communication per iteration

```
phase  group   op                 for
fwd    TP      all-reduce         embed, attn-out, CE
fwd    EP      all-to-all         dispatch tokens
fwd    TP      all-reduce         expert out (inside expert)
fwd    EP      all-to-all         combine tokens
bwd    TP      all-reduce         dy, dh_exp, dx
bwd    EP      all-to-all ×2      grads: dispatch + combine
opt    DP      reduce-scatter     dense grads only
opt    DP      all-gather         dense params only
```

### 5.8 Memory per GPU

```
                          params  grads  momentum
no parallelism              24     24      24
TP2 + ZeRO-1 (no EP)        14     14       7    ← every GPU holds both experts' TP shard
TP2 + EP2 + ZeRO-1          12     12       7    ← each GPU holds only its expert
  ├ dense                   10     10       5
  └ expert                   2      2       2
```

Without EP, each GPU holds 6 dense + 4 router + 4 expert values (both experts' TP shard) = 14, all DP-replicated, so ZeRO-1 halves momentum to 7. With EP, each GPU holds only its own expert (2 values instead of 4), which cuts params and grads; momentum stays at 7 because expert state can no longer be sharded across DP.

---

## 6. ZeRO-2 (Data Parallel Only)

ZeRO-2 shards **gradients** as well as optimizer state. The forward and backward math, and the final weights, are identical to ZeRO-1 (Section 3.3). The only change is *when* gradients are synchronized and freed: gradients are grouped into buckets in the order backward produces them (last layer first). As soon as a bucket is complete it is reduced to the rank that owns it, and every other rank frees its copy immediately.

### 6.1 Setup

```
flat buffer:  [E_A  E_B  wq  wk  wv | wo  w1  w2  U_A  U_B]
init:         [ 1   .5   0   1   1  |  1   1   1  .5   −.5]
               └──── bucket A ─────┘  └───── bucket B ─────┘
               owner: GPU0            owner: GPU1
               (grads + momentum live only on the owner)
params replicated on both GPUs

GPU0: input [A, B] → target [B, A]
GPU1: input [B, B] → target [B, A]
```

Bucket B holds the head, MLP and attention out-projection, which backward reaches first. Bucket A holds the rest of attention and the embedding, which backward reaches last.

### 6.2 Forward (identical to Section 3.3)

### 6.3 Backward, with bucket events

**Backward**
```
                          GPU0                    GPU1
dL/dy                     [1, 1]                  [1, 1]
dh = 1 + w1·w2            [2, 2]                  [2, 2]
dw2 = Σ relu(w1·h)        2 + 5 = 7               4 + 4 = 8
dw1 = Σ w2·h·dL/dy        7                       8
dwo = Σ dh·a              2·1 + 2·2 = 6           2·2 + 2·2 = 8
da = dh·wo                [2, 2]                  [2, 2]
dwv = da0·x0 + da1·(p·x)  2·1 + 2·2 = 6           2·2 + 2·2 = 8
dp = da1·v                [2, 6]                  [4, 4]
ds = p·(dp − p·dp)        [−1, 1]                 [0, 0]
dq1 = ds·k                −1·1 + 1·3 = 2          0
dwq = dq1·x1              6                       0
dk = ds·q1                [0, 0]                  [0, 0]
dwk                       0                       0

local grads [wq wk wv wo w1 w2]:
  GPU0  [6, 0, 6, 6, 7, 7]
  GPU1  [0, 0, 8, 8, 8, 8]
```

**Reduce-scatter**
```
avg = [3, 0, 7, 7, 7.5, 7.5]
GPU0 keeps [3, 0, 7] (wq,wk,wv)    GPU1 keeps [7, 7.5, 7.5] (wo,w1,w2)
```

**Optimizer step (`lr = 0.01`, `m = g`)**
```
GPU0:  m = [3, 0, 7]         w = [0,1,1] − .01·m = [−0.03, 1, 0.93]
GPU1:  m = [7, 7.5, 7.5]     w = [1,1,1] − .01·m = [0.93, 0.925, 0.925]
```

**All-gather**
```
both GPUs: [wq, wk, wv, wo, w1, w2] = [−0.03, 1, 0.93, 0.93, 0.925, 0.925]
```

**Memory**
```
          params  grads  momentum  total
DDP         6      6       6        18
ZeRO-1      6      6       3        15
```

### 3.3 End to end: tokens → loss → gradients → update

This is the model (Variant 1) used everywhere else in the report.

**Setup**
```
flat buffer:  [E_A  E_B  wq  wk  wv | wo  w1  w2  U_A  U_B]
init:         [ 1   .5   0   1   1  |  1   1   1  .5   −.5]
               └──── GPU0 owns m ──┘   └──── GPU1 owns m ───┘
params + grads replicated on both GPUs; momentum sharded

GPU0: input [A, B] → target [B, A]
GPU1: input [B, B] → target [B, A]
```

**Forward**
```
                        GPU0                  GPU1
embed x = E[ids]        [1, .5]               [.5, .5]
q = wq·x                [0, 0]                [0, 0]
k = wk·x                [1, .5]               [.5, .5]
v = wv·x                [1, .5]               [.5, .5]
tok1 scores q1·k        [0, 0]                [0, 0]
p = softmax             [.5, .5]              [.5, .5]
a = [v0, p·v]           [1, .75]              [.5, .5]
h = x + wo·a            [2, 1.25]             [1, 1]
u = w1·h                [2, 1.25]             [1, 1]
y = h + w2·relu(u)      [4, 2.5]              [2, 2]
logits tok0 [A, B]      [2, −2]               [1, −1]
logits tok1 [A, B]      [1.25, −1.25]         [1, −1]
probs tok0              [.982, .018]          [.881, .119]
probs tok1              [.924, .076]          [.881, .119]
loss tok0 (tgt B)       4.018                 2.127
loss tok1 (tgt A)       .079                  .127
L (mean)                2.049                 1.127
```

**Backward**
```
                          GPU0                    GPU1
dlogits = (p − 1hot)/2
  tok0                    [.491, −.491]           [.440, −.440]
  tok1                    [−.038, .038]           [−.060, .060]
dU = Σ dlogits·y          [1.869, −1.869]         [.762, −.762]
dy = dlogits·U            [.491, −.038]           [.440, −.060]
── MLP ──
dw2 = Σ dy·relu(u)        .491·2 − .038·1.25      .440·1 − .060·1
                          = .935                  = .381
du = dy·w2                [.491, −.038]           [.440, −.060]
dw1 = Σ du·h              .935                    .381
dh = dy + du·w1           [.982, −.076]           [.881, −.119]
── attention ──
dwo = Σ dh·a              .982·1 − .076·.75       .881·.5 − .119·.5
                          = .925                  = .381
  ▶ bucket B [wo w1 w2 U_A U_B] complete → reduce to owner GPU1 (async)
da = dh·wo                [.982, −.076]           [.881, −.119]
dv = [da0 + p0·da1,       [.944, −.038]           [.821, −.060]
      p1·da1]
dp = da1·v                [−.076, −.038]          [−.060, −.060]
ds = p·(dp − p·dp)        [−.009, .009]           [0, 0]
dq1 = ds·k                −.005                   0
dk = ds·q1                [0, 0]                  [0, 0]
dwv = Σ dv·x              .925                    .381
dwq = dq1·x1              −.002                   0
dwk                       0                       0
dx = dh + dv·wv + ...     [1.926, −.114]          [1.702, −.179]
── embedding ──
dE_A (tokens that are A)  1.926 (tok0)            0
dE_B (tokens that are B)  −.114 (tok1)            1.702 − .179 = 1.523
  ▶ bucket A [E_A E_B wq wk wv] complete → reduce to owner GPU0
```

### 6.4 Bucket reductions

**Bucket B = [wo w1 w2 U_A U_B]** — launched as soon as `dwo` is computed, overlapping with the rest of backward:
```
            wo     w1     w2     U_A     U_B
GPU0      .925   .935   .935   1.869  −1.869
GPU1      .381   .381   .381    .762   −.762
  → GPU1 keeps avg [.653  .658  .658  1.315  −1.315]
  → GPU0 frees its bucket B grads ✗
```

**Bucket A = [E_A E_B wq wk wv]** — launched when the embedding gradient is done:
```
            E_A     E_B    wq    wk    wv
GPU0      1.926   −.114  −.002   0   .925
GPU1        0     1.523    0     0   .381
  → GPU0 keeps avg [.963  .705  −.001  0  .653]
  → GPU1 frees its bucket A grads ✗
```

The two reduces together are exactly one reduce-scatter, so communication volume equals ZeRO-1.

**Gradient memory over time on GPU0**
```
                  ZeRO-1                  ZeRO-2
after head/MLP    [· · · · · |█ █ █ █ █]  [· · · · · |█ █ █ █ █]
bucket B sent     [· · · · · |█ █ █ █ █]  [· · · · · |· · · · ·]  ← freed
after embedding   [█ █ █ █ █ |█ █ █ █ █]  [█ █ █ █ █ |· · · · ·]
bucket A sent     [█ █ █ █ █ |█ █ █ █ █]  [█ █ █ █ █ |· · · · ·]
at optimizer      10 values held          5 values held
```

### 6.5 Optimizer step (identical to ZeRO-1)

```
GPU0 (E_A E_B wq wk wv):
  m = [.963  .705  −.001  0  .653]
  w = [1  .5  0  1  1] − .1·m = [.904  .430  .0001  1  .935]

GPU1 (wo w1 w2 U_A U_B):
  m = [.653  .658  .658  1.315  −1.315]
  w = [1  1  1  .5  −.5] − .1·m = [.935  .934  .934  .368  −.368]
```

### 6.6 All-gather

```
both GPUs: [.904 .430 .0001 1 .935 .935 .934 .934 .368 −.368]
```

### 6.7 Memory per GPU

```
          params  grads  momentum  total
DDP         10     10      10       30
ZeRO-1      10     10       5       25
ZeRO-2      10      5       5       20
```

### 6.8 ZeRO-1 vs ZeRO-2 at a glance

```
                     ZeRO-1                   ZeRO-2
grads kept           full, then use own       own shard only
                     slice
sync timing          can wait until end       bucket by bucket
                     of backward              during backward
comm volume          RS + AG                  RS + AG (same)
grad accumulation    accumulate full local    must reduce-scatter
 (N microbatches)    grads, sync once         every microbatch
                                              (N× grad comm)
```

The last row is the real tradeoff. With heavy gradient accumulation, ZeRO-1 syncs gradients once per step while ZeRO-2 syncs once per microbatch. That is why pipeline-parallel setups with many microbatches often prefer ZeRO-1.

---

## 7. ZeRO-2 + Tensor Parallelism

Same model and layout as Section 4, but gradients are now sharded too. Each DP group `{0,2}` and `{1,3}` runs its own ZeRO-2 instance over its own TP shard. The two DP groups communicate concurrently with each other, and concurrently with the TP all-reduces that continue during backward.

### 7.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    ids [A,B] → tgt [B,A]
DP1:        GPU2    GPU3    ids [B,B] → tgt [B,A]
TP groups {0,1} {2,3}    DP groups {0,2} {1,3}

per TP shard, flat buffer (8):
        [ E   wq  wk  wv | wo   w1  w2   U  ]
TP0:    [ 1   0   1   1  | .5   1   .5   .5 ]
TP1:    [ .5  0   1   2  | .25  2   .25 −.5 ]
          └─ bucket A ──┘  └─ bucket B ───┘
          owner: DP0        owner: DP1
          (grads + momentum live only on the owner)
```

Backward runs head → MLP → attention → embedding, so bucket B `[wo w1 w2 U]` fills first.

### 7.2 Forward (identical to Section 4.3)

**Forward — replica 0 (GPU0 | GPU1)**
```
                     GPU0 (TP0)          GPU1 (TP1)
embed partial        [1, 0]              [0, .5]        (0 if vocab row not mine)
  ── TP AR ──→ x = [1, .5]
q = wq·x             [0, 0]              [0, 0]
k = wk·x             [1, .5]             [1, .5]
v = wv·x             [1, .5]             [2, 1]
tok1 scores q1·k     [0, 0]              [0, 0]
p = softmax          [.5, .5]            [.5, .5]
a = [v0, p·v]        [1, .75]            [2, 1.5]
o = wo·a (partial)   [.5, .375]          [.5, .375]
  ── TP AR ──→ attn = [1, .75]
h = x + attn         [2, 1.25]           [2, 1.25]      (replicated)
u = w1·h             [2, 1.25]           [4, 2.5]
relu(u)              [2, 1.25]           [4, 2.5]
w2·relu (partial)    [1, .625]           [1, .625]
  ── TP AR ──→ mlp = [2, 1.25]
y = h + mlp          [4, 2.5]            [4, 2.5]
local logits z       z_A = [2, 1.25]     z_B = [−2, −1.25]
vocab-parallel CE:
  ── TP AR max ──→   tok0 2              tok1 1.25
  ── TP AR Σexp ──→  tok0 1 + .018 = 1.018    tok1 1 + .082 = 1.082
  ── TP AR target ─→ tok0 z_B = −2 (from GPU1)    tok1 z_A = 1.25 (from GPU0)
  loss/tok           tok0 4.018          tok1 .079
L = 2.049
probs                p_A = [.982, .924]  p_B = [.018, .076]
```

**Forward — replica 1 (GPU2 | GPU3)**
```
                     GPU2 (TP0)          GPU3 (TP1)
embed partial        [0, 0]              [.5, .5]
  ── TP AR ──→ x = [.5, .5]
q = wq·x             [0, 0]              [0, 0]
k = wk·x             [.5, .5]            [.5, .5]
v = wv·x             [.5, .5]            [1, 1]
p                    [.5, .5]            [.5, .5]
a                    [.5, .5]            [1, 1]
o = wo·a             [.25, .25]          [.25, .25]
  ── TP AR ──→ attn = [.5, .5]
h                    [1, 1]              [1, 1]
u = w1·h             [1, 1]              [2, 2]
w2·relu              [.5, .5]            [.5, .5]
  ── TP AR ──→ mlp = [1, 1]
y                    [2, 2]              [2, 2]
local logits         z_A = [1, 1]        z_B = [−1, −1]
CE: max [1, 1], Σexp 1.135 each
  loss/tok           tok0 (B) 2.127      tok1 (A) .127
L = 1.127
probs                p_A = [.881, .881]  p_B = [.119, .119]
```

### 7.3 Backward, with TP collectives and ZeRO-2 bucket events interleaved

**Backward — replica 0 (GPU0 | GPU1)**
```
                       GPU0 (TP0)                GPU1 (TP1)
dz = (p − 1hot)/2      [.491, −.038]             [−.491, .038]
dU = Σ dz·y            .491·4 − .038·2.5 = 1.869 −1.869
dy partial = dz·U      [.245, −.019]             [.245, −.019]
  ── TP AR ──→ dy = [.491, −.038]
── MLP ──
dw2 = Σ dy·relu(u)     .491·2 − .038·1.25 = .935 .491·4 − .038·2.5 = 1.869
du = dy·w2             [.245, −.019]             [.123, −.009]
dw1 = Σ du·h           .467                      .234
dh partial = du·w1     [.245, −.019]             [.245, −.019]
  ── TP AR + residual ──→ dh = dy + [.491, −.038] = [.982, −.076]
── attention ──
dwo = Σ dh·a           .982·1 − .076·.75 = .925  .982·2 − .076·1.5 = 1.850
  ▶ bucket B [wo w1 w2 U] complete → DP reduce launched (async, overlaps the TP AR below)
da = dh·wo             [.491, −.038]             [.245, −.019]
dv = [da0+p0·da1,      [.472, −.019]             [.236, −.009]
      p1·da1]
dp = da1·v             [−.038, −.019]            [−.038, −.019]
ds = p·(dp − p·dp)     [−.005, .005]             [−.005, .005]
dq1 = ds·k             −.002                     −.002
dk = ds·q1             [0, 0]                    [0, 0]
dwv = Σ dv·x           .472 − .019·.5 = .463     .231
dwq = dq1·x1           −.001                     −.001
dwk                    0                         0
dx partial             [.472, −.019]             [.472, −.019]
  = dv·wv + dq·wq + dk·wk
  ── TP AR + residual ──→ dx = dh + [.944, −.038] = [1.926, −.114]
── embedding (vocab-parallel, no comm) ──
dE = Σ dx for my ids   E_A ← tok0: 1.926         E_B ← tok1: −.114
  ▶ bucket A [E wq wk wv] complete → DP reduce launched
```

**Backward — replica 1 (GPU2 | GPU3)**
```
                       GPU2 (TP0)                GPU3 (TP1)
dz                     [.440, −.060]             [−.440, .060]
dU                     .440·2 − .060·2 = .762    −.762
dy partial             [.220, −.030]             [.220, −.030]
  ── TP AR ──→ dy = [.440, −.060]
dw2                    .381                      .762
du = dy·w2             [.220, −.030]             [.110, −.015]
dw1                    .190                      .095
dh partial             [.220, −.030]             [.220, −.030]
  ── TP AR + residual ──→ dh = [.881, −.119]
dwo = Σ dh·a           .881·.5 − .119·.5 = .381  .762
  ▶ bucket B [wo w1 w2 U] complete → DP reduce launched (async, overlaps the TP AR below)
da                     [.440, −.060]             [.220, −.030]
dv                     [.411, −.030]             [.205, −.015]
dp = da1·v             [−.030, −.030]            [−.030, −.030]
ds                     [0, 0]  (equal v's)       [0, 0]
dwv                    .190                      .095
dwq, dwk               0, 0                      0, 0
dx partial             [.411, −.030]             [.411, −.030]
  ── TP AR + residual ──→ dx = [.881, −.119] + [.821, −.060] = [1.702, −.179]
dE                     E_A: 0 (no A tokens)      E_B ← tok0,tok1: 1.702 − .179 = 1.523
  ▶ bucket A [E wq wk wv] complete → DP reduce launched
```

### 7.4 ZeRO-2 gradient reduction, bucket by bucket

**Bucket B = [wo w1 w2 U]** (fills first)
```
DP group {0,2}:     wo     w1     w2      U
  GPU0            .925   .467   .935   1.869
  GPU2            .381   .190   .381    .762
  → GPU2 keeps avg [.653   .329   .658   1.315]     GPU0 frees ✗

DP group {1,3}:
  GPU1           1.850   .234  1.869  −1.869
  GPU3            .762   .095   .762   −.762
  → GPU3 keeps avg [1.306  .164  1.315  −1.315]     GPU1 frees ✗
```

**Bucket A = [E wq wk wv]**
```
DP group {0,2}:      E       wq     wk    wv
  GPU0           1.926    −.001    0   .463
  GPU2               0        0    0   .190
  → GPU0 keeps avg [.963   −.0006   0   .327]     GPU2 frees ✗

DP group {1,3}:
  GPU1           −.114    −.001    0   .231
  GPU3           1.523        0    0   .095
  → GPU1 keeps avg [.705   −.0006   0   .163]     GPU3 frees ✗
```

**What each GPU holds at the optimizer step**
```
GPU0: grads [E wq wk wv] of TP0     (4 values)
GPU1: grads [E wq wk wv] of TP1
GPU2: grads [wo w1 w2 U] of TP0
GPU3: grads [wo w1 w2 U] of TP1
→ each GPU holds 1/4 of all model gradients
```

### 7.5 Optimizer step (`lr = 0.1`, `m = g`)

```
GPU0  [E wq wk wv]   TP0  [1  0  1  1]       m = [.963 −.0006 0 .327]       → [.904  .0001  1  .967]
GPU1  [E wq wk wv]   TP1  [.5 0  1  2]       m = [.705 −.0006 0 .163]       → [.430  .0001  1  1.984]
GPU2  [wo w1 w2 U]   TP0  [.5 1  .5 .5]      m = [.653 .329 .658 1.315]     → [.435  .967  .434  .368]
GPU3  [wo w1 w2 U]   TP1  [.25 2 .25 −.5]    m = [1.306 .164 1.315 −1.315]  → [.119  1.984 .118  −.368]
```

### 7.6 All-gather within DP groups

```
{0,2} TP0: [.904 .0001 1 .967 | .435 .967 .434 .368]
{1,3} TP1: [.430 .0001 1 1.984 | .119 1.984 .118 −.368]
```

### 7.7 Memory per GPU

```
                  params  grads  momentum
DP only             16     16      16
DP + ZeRO-2         16      8       8
TP2                  8      8       8
TP2 + ZeRO-1         8      8       4
TP2 + ZeRO-2         8      4       4
```

A caveat for real models: parameters that are *replicated* across TP (LayerNorm weights, biases, an MoE router) behave differently under sequence parallelism. With SP, each TP rank sees only part of the sequence and computes only a partial gradient for those parameters. They need a TP all-reduce first, and only then the DP reduce-scatter.

---

## 8. ZeRO-2 + TP + Expert Parallelism

Same model and layout as Section 5, with gradient sharding added for the dense parameters. Expert gradients are unaffected: with expert-DP = 1 there is no DP group to shard them across, so they stay full and local.

### 8.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    ids [A,B]   hosts Expert 0
DP1:        GPU2    GPU3    ids [B,B]   hosts Expert 1
TP {0,1} {2,3}    DP = EP {0,2} {1,3}    expert-DP = 1

DENSE flat buffer per TP shard (10):
        [ E   wq  wk  wv  wo  | U    r0  r1  b0  b1  ]
TP0:    [ 1   0   1   1   .5  | .5   1   0   0   1.5 ]
TP1:    [ .5  0   1   2   .25 | −.5  1   0   0   1.5 ]
          └─ bucket A (DP0) ─┘  └─ bucket B (DP1) ──┘

EXPERTS (separate buffer, not part of ZeRO):
          TP0 shard       TP1 shard       output
E0        w1=1  w2=.5     w1=2  w2=.25    = h       GPU0, GPU1
E1        w1=1  w2=.25    w1=1  w2=.25    = .5·h    GPU2, GPU3
```

Compared with Section 7, the buffer layout changes in two ways: `w1` and `w2` leave the dense buffer and become expert parameters, and the router `[r0 r1 b0 b1]` joins it. Backward reaches the head and router before attention, so bucket B `[U r0 r1 b0 b1]` fills first.

### 8.2 Forward (identical to Section 5.2)

**Forward — embedding and attention (TP, identical values to the dense model)**
```
                     rep0: GPU0 | GPU1           rep1: GPU2 | GPU3
embed partial        [1, 0]   | [0, .5]          [0, 0]    | [.5, .5]
  ── TP AR ──→       x = [1, .5]                 x = [.5, .5]
q = wq·x             [0, 0]   | [0, 0]           [0, 0]    | [0, 0]
k = wk·x             [1, .5]  | [1, .5]          [.5, .5]  | [.5, .5]
v = wv·x             [1, .5]  | [2, 1]           [.5, .5]  | [1, 1]
p                    [.5, .5] | [.5, .5]         [.5, .5]  | [.5, .5]
a = [v0, p·v]        [1, .75] | [2, 1.5]         [.5, .5]  | [1, 1]
o = wo·a             [.5, .375] | [.5, .375]     [.25, .25] | [.25, .25]
  ── TP AR ──→       attn = [1, .75]             attn = [.5, .5]
h = x + attn         [2, 1.25]                   [1, 1]

tokens:  t0, t1 (replica 0)      t2, t3 (replica 1)
```

**Forward — router (local; computed identically on both TP ranks)**
```
tok  h      logits = r·h + b    probs [E0, E1]    → expert   gate
t0   2      [2, 1.5]            [.622, .378]      → E0       .622
t1   1.25   [1.25, 1.5]         [.438, .562]      → E1       .562
t2   1      [1, 1.5]            [.378, .622]      → E1       .622
t3   1      [1, 1.5]            [.378, .622]      → E1       .622
```

**Forward — dispatch all-to-all (EP groups {0,2} and {1,3})**
```
before:  GPU0/1: [t0, t1]          GPU2/3: [t2, t3]
GPU0 → GPU2: t1 (h = 1.25)         GPU2 → GPU0: nothing
GPU1 → GPU3: t1 (h = 1.25)         GPU3 → GPU1: nothing
after:   E0 hosts (GPU0/1): [t0]   E1 hosts (GPU2/3): [t1, t2, t3]   ← imbalanced load
```

**Forward — experts (TP inside each expert)**
```
Expert 0, token t0 (h = 2):
                     GPU0 (w1=1, w2=.5)    GPU1 (w1=2, w2=.25)
  u = w1·h           2                     4
  relu(u)            2                     4
  w2·relu (partial)  1                     1
    ── TP AR {0,1} ──→ out_t0 = 2

Expert 1, tokens t1, t2, t3 (h = [1.25, 1, 1]):
                     GPU2 (w1=1, w2=.25)   GPU3 (w1=1, w2=.25)
  u = w1·h           [1.25, 1, 1]          [1.25, 1, 1]
  w2·relu (partial)  [.3125, .25, .25]     [.3125, .25, .25]
    ── TP AR {2,3} ──→ out = [.625, .5, .5]
```

**Forward — combine all-to-all, then gated residual**
```
GPU2 → GPU0: out_t1 = .625         GPU3 → GPU1: out_t1 = .625

y = h + gate·out
  t0:  2    + .622·2    = 3.245
  t1:  1.25 + .562·.625 = 1.601
  t2:  1    + .622·.5   = 1.311
  t3:  1    + .622·.5   = 1.311
```

**Forward — LM head and CE (vocab-parallel TP)**
```
replica 0:           GPU0 z_A             GPU1 z_B
  logits             [1.622, .801]        [−1.622, −.801]
  TP AR max          tok0 1.622           tok1 .801
  TP AR Σexp         tok0 1.039           tok1 1.202
  loss/tok           tok0 (B) 3.283       tok1 (A) .184
  L = 1.733          p_A = [.962, .832]   p_B = [.038, .168]

replica 1:           GPU2 z_A             GPU3 z_B
  logits             [.656, .656]         [−.656, −.656]
  TP AR Σexp         1.270 each
  loss/tok           tok0 (B) 1.550       tok1 (A) .239
  L = .894           p_A = [.788, .788]   p_B = [.212, .212]

global loss = (1.733 + .894)/2 = 1.313
```

### 8.3 Backward, with bucket events

**Backward — LM head (per replica)**
```
                     replica 0                     replica 1
dz TP0 (A column)    [.481, −.084]                 [.394, −.106]
dz TP1 (B column)    [−.481, .084]                 [−.394, .106]
dU_A = Σ dz·y        .481·3.245 − .084·1.601       .394·1.311 − .106·1.311
                     = 1.427                       = .377
dU_B                 −1.427                        −.377
dy partial = dz·U    [.241, −.042] on each TP rank [.197, −.053] on each TP rank
  ── TP AR ──→       dy: t0 .481   t1 −.084        dy: t2 .394   t3 −.106
```

**Backward — MoE on the token owner (local)**
```
tok   d_out = dy·gate      d_gate = dy·out
t0    .481·.622 = .300     .481·2     = .962
t1   −.084·.562 = −.047   −.084·.625  = −.052
t2    .394·.622 = .245     .394·.5    = .197
t3   −.106·.622 = −.066   −.106·.5    = −.053
```

**Backward — router (softmax: `dlogit_j = p_j·(1[j = sel] − p_sel)·d_gate`, then `dh_router = dlogit·r`)**
```
tok   dlogit [E0, E1]     dh_router (r = [1, 0])
t0    [.226, −.226]       .226
t1    [.013, −.013]       .013
t2    [−.046, .046]       −.046
t3    [.013, −.013]       .013

router grads (dr = Σ dlogit·h, db = Σ dlogit):
                 dr0     dr1     db0     db1
  replica 0     .469   −.469    .239   −.239     (GPU0 and GPU1 identical)
  replica 1    −.034    .034   −.034    .034     (GPU2 and GPU3 identical)
```

**Backward — dispatch-grads all-to-all (EP)**
```
GPU0 → GPU2: d_out_t1 = −.047      GPU1 → GPU3: d_out_t1 = −.047
```

**Backward — experts (on the host GPUs)**
```
Expert 0, t0 (d_out = .300, h = 2):
                       GPU0 (w1=1, w2=.5)    GPU1 (w1=2, w2=.25)
  dw2 = d_out·relu(u)  .300·2 = .599         .300·4 = 1.198
  du = d_out·w2        .150                  .075
  dw1 = du·h           .300                  .150
  dh partial = du·w1   .150                  .150
    ── TP AR {0,1} ──→ dh_exp_t0 = .300

Expert 1, t1 t2 t3 (d_out = [−.047, .245, −.066], h = [1.25, 1, 1]):
                       GPU2 (w1=1, w2=.25)          GPU3 (identical)
  dw2 = Σ d_out·relu   −.059 + .245 − .066 = .120
  du = d_out·w2        [−.012, .061, −.017]
  dw1 = Σ du·h         −.015 + .061 − .017 = .030
  dh partial = du·w1   [−.012, .061, −.017]
    ── TP AR {2,3} ──→ dh_exp = [−.024, .123, −.033]
```

**Backward — combine-grads all-to-all (EP)**
```
GPU2 → GPU0: dh_exp_t1 = −.024     GPU3 → GPU1: dh_exp_t1 = −.024
```

**Backward — total dh (local)**
```
dh = dy + dh_exp + dh_router
  t0:   .481 + .300 + .226 = 1.007
  t1:  −.084 − .024 + .013 = −.095
  t2:   .394 + .123 − .046 = .470
  t3:  −.106 − .033 + .013 = −.127
```
**▶ Bucket B `[U r0 r1 b0 b1]` is complete here → DP reduce launched (async).**

**Backward — attention, replica 0 (dh = [1.007, −.095])**
```
                     GPU0 (TP0)                 GPU1 (TP1)
dwo = Σ dh·a         1.007 − .095·.75 = .936    2.014 − .095·1.5 = 1.872
da = dh·wo           [.504, −.047]              [.252, −.024]
dv                   [.480, −.024]              [.240, −.012]
dp = da1·v           [−.047, −.024]             [−.047, −.024]
ds                   [−.006, .006]              [−.006, .006]
dq1                  −.003                      −.003
dwv                  .468                       .234
dwq, dwk             −.0015, 0                  −.0015, 0
dx partial           [.480, −.024]              [.480, −.024]
  ── TP AR + residual ──→ dx = [1.007, −.095] + [.960, −.047] = [1.967, −.142]
dE                   E_A ← t0: 1.967            E_B ← t1: −.142
```

**Backward — attention, replica 1 (dh = [.470, −.127])**
```
                     GPU2 (TP0)                 GPU3 (TP1)
dwo                  .470·.5 − .127·.5 = .172   .344
da                   [.235, −.063]              [.118, −.032]
dv                   [.203, −.032]              [.102, −.016]
dp                   [−.032, −.032]             [−.032, −.032]
ds                   [0, 0]                     [0, 0]
dwv                  .086                       .043
dwq, dwk             0, 0                       0, 0
dx partial           [.203, −.032]              [.203, −.032]
  ── TP AR + residual ──→ dx = [.470, −.127] + [.407, −.063] = [.877, −.190]
dE                   E_A: 0                     E_B ← t2, t3: .687
```
**▶ Bucket A `[E wq wk wv wo]` is complete here → DP reduce launched.**

### 8.4 ZeRO-2 dense reduction

**Bucket B = [U r0 r1 b0 b1]**
```
DP {0,2}:      U      r0     r1     b0     b1
  GPU0      1.427   .469  −.469   .239  −.239
  GPU2       .377  −.034   .034  −.034   .034
  → GPU2 keeps [.902  .217  −.217  .103  −.103]    GPU0 frees ✗

DP {1,3}:
  GPU1     −1.427   .469  −.469   .239  −.239
  GPU3      −.377  −.034   .034  −.034   .034
  → GPU3 keeps [−.902  .217  −.217  .103  −.103]   GPU1 frees ✗
```

**Bucket A = [E wq wk wv wo]**
```
DP {0,2}:      E       wq     wk    wv     wo
  GPU0      1.967  −.0015    0   .468   .936
  GPU2          0       0    0   .086   .172
  → GPU0 keeps [.983  −.0008   0   .277   .554]    GPU2 frees ✗

DP {1,3}:
  GPU1      −.142  −.0015    0   .234  1.872
  GPU3       .687       0    0   .043   .344
  → GPU1 keeps [.273  −.0008   0   .139  1.108]    GPU3 frees ✗
```

### 8.5 Expert gradients (no DP reduction; ×½ applied locally)

```
            dw1 raw → final     dw2 raw → final     tokens
GPU0  E0    .300 → .150         .599 → .300         t0 (rep 0)
GPU1  E0    .150 → .075         1.198 → .599        t0 (rep 0)
GPU2  E1    .030 → .015         .120 → .060         t1 (rep 0) + t2, t3 (rep 1)
GPU3  E1    .030 → .015         .120 → .060         same
```

### 8.6 Optimizer step (`lr = 0.1`, `m = g`)

```
GPU0  dense [E wq wk wv wo]  [1 0 1 1 .5]
        m = [.983 −.0008 0 .277 .554]       → [.902  .0001  1  .972  .445]
      E0 tp0 [w1 w2]  [1 .5]    m = [.150 .300]   → [.985  .470]
GPU1  dense [E wq wk wv wo]  [.5 0 1 2 .25]
        m = [.273 −.0008 0 .139 1.108]      → [.473  .0001  1  1.986  .139]
      E0 tp1 [w1 w2]  [2 .25]   m = [.075 .599]   → [1.993  .190]
GPU2  dense [U r0 r1 b0 b1]  [.5 1 0 0 1.5]
        m = [.902 .217 −.217 .103 −.103]    → [.410  .978  .022  −.010  1.510]
      E1 tp0 [w1 w2]  [1 .25]   m = [.015 .060]   → [.9985  .244]
GPU3  dense [U r0 r1 b0 b1]  [−.5 1 0 0 1.5]
        m = [−.902 .217 −.217 .103 −.103]   → [−.410  .978  .022  −.010  1.510]
      E1 tp1 [w1 w2]  [1 .25]   m = [.015 .060]   → [.9985  .244]
```

### 8.7 All-gather (dense only; experts are already in place)

```
{0,2} TP0: [.902 .0001 1 .972 .445 | .410 .978 .022 −.010 1.510]
{1,3} TP1: [.473 .0001 1 1.986 .139 | −.410 .978 .022 −.010 1.510]
```

### 8.8 Full communication log for one step

```
#   phase  group   op           payload
1   fwd    TP      AR           embed x
2   fwd    TP      AR           attn out
3   fwd    EP      all-to-all   h of t1 → E1
4   fwd    TP      AR           expert out (E0: t0; E1: t1, t2, t3)
5   fwd    EP      all-to-all   out of t1 → owner
6   fwd    TP      AR ×3        CE max, Σexp, target logit
7   bwd    TP      AR           dy
8   bwd    EP      all-to-all   d_out of t1 → E1
9   bwd    TP      AR           dh_exp inside experts
10  bwd    EP      all-to-all   dh_exp of t1 → owner
11  bwd    DP      reduce       bucket B (overlaps 12–13)
12  bwd    TP      AR           dx
13  bwd    DP      reduce       bucket A
14  opt    DP      all-gather   dense params
```

### 8.9 Memory per GPU

```
                        params         grads          momentum
                     dense+expert   dense+expert   dense+expert
ZeRO-1 + TP + EP      10+2 = 12      10+2 = 12       5+2 = 7
ZeRO-2 + TP + EP      10+2 = 12       5+2 = 7        5+2 = 7
```

### 8.10 Process groups in this setup

```
group        members          used for
TP           {0,1} {2,3}      AR in fwd/bwd, every layer
EP           {0,2} {1,3}      all-to-all for MoE tokens + grads
dense DP     {0,2} {1,3}      ZeRO-2 reduce-scatter / all-gather
expert DP    {0} {1} {2} {3}  size 1 → no-op
```

Here EP and dense DP happen to be the same ranks, which is why expert-DP collapses to 1. At real scale they differ. For example, with 64 GPUs, TP = 8, DP = 8 and EP = 4, expert-DP = 2: experts get their own reduce-scatter/all-gather over a smaller, differently shaped group than the dense parameters, and the framework runs two independent distributed-optimizer instances.

---

## 9. ZeRO-3 / FSDP + Tensor Parallelism

ZeRO-3 (implemented in PyTorch as FSDP) shards **parameters** as well. No GPU holds a full copy of any layer at rest. Parameters are grouped into **units** (typically one per layer). Right before a unit is used it is all-gathered, and right after it is used it is freed ("resharded"). Backward all-gathers each unit a second time, computes its gradients, and immediately reduce-scatters them. After the optimizer step, **no all-gather is needed**: the updated shards simply wait for the next forward's gathers.

The math and final weights are the same as Sections 4 and 7.

### 9.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    ids [A,B] → tgt [B,A]
DP1:        GPU2    GPU3    ids [B,B] → tgt [B,A]
TP groups {0,1} {2,3}     DP (FSDP) groups {0,2} {1,3}

FSDP units per TP shard (each flattened and split in half over DP):
unit    params            DP0 shard     DP1 shard
root    [E, U]            E             U          (embedding + LM head)
attn    [wq wk wv wo]     wq wk         wv wo
mlp     [w1 w2]           w1            w2

RESIDENT on each GPU (params = grads = momentum shard):
GPU0 (dp0,tp0):  E_A = 1     wq = 0  wk = 1      w1 = 1
GPU2 (dp1,tp0):  U_A = .5    wv = 1  wo = .5     w2 = .5
GPU1 (dp0,tp1):  E_B = .5    wq = 0  wk = 1      w1 = 2
GPU3 (dp1,tp1):  U_B = −.5   wv = 2  wo = .25    w2 = .25
```

The embedding and head are placed in the root unit, as FSDP does with parameters not wrapped by a child unit. The root is gathered at the start of forward and kept until the end of backward, because the head is needed first in backward.

### 9.2 Forward

**F1. All-gather root (DP); kept through backward**
```
{0,2}: GPU0 E_A = 1   + GPU2 U_A = .5    → both hold [E_A = 1, U_A = .5]
{1,3}: GPU1 E_B = .5  + GPU3 U_B = −.5   → both hold [E_B = .5, U_B = −.5]
```

**F2. Embedding (vocab-parallel)**
```
                 rep0: GPU0 | GPU1       rep1: GPU2 | GPU3
embed partial    [1, 0]  | [0, .5]       [0, 0]  | [.5, .5]
  ── TP AR ──→   x = [1, .5]             x = [.5, .5]
```

**F3. All-gather attn (DP); prefetched during F2**
```
{0,2}: GPU0 [wq = 0, wk = 1] + GPU2 [wv = 1, wo = .5]    → [0, 1, 1, .5]
{1,3}: GPU1 [wq = 0, wk = 1] + GPU3 [wv = 2, wo = .25]   → [0, 1, 2, .25]
```

**F4. Attention compute**
```
                 rep0: GPU0 | GPU1             rep1: GPU2 | GPU3
q = wq·x         [0, 0]     | [0, 0]           [0, 0]     | [0, 0]
k = wk·x         [1, .5]    | [1, .5]          [.5, .5]   | [.5, .5]
v = wv·x         [1, .5]    | [2, 1]           [.5, .5]   | [1, 1]
tok1 scores      [0, 0]     | [0, 0]           [0, 0]     | [0, 0]
p                [.5, .5]   | [.5, .5]         [.5, .5]   | [.5, .5]
a = [v0, p·v]    [1, .75]   | [2, 1.5]         [.5, .5]   | [1, 1]
o = wo·a         [.5, .375] | [.5, .375]       [.25, .25] | [.25, .25]
  ── TP AR ──→   attn = [1, .75]               attn = [.5, .5]
h = x + attn     [2, 1.25]                     [1, 1]
```

**F5. Free attn (reshard)**
```
GPU0, GPU1 drop [wv, wo]        GPU2, GPU3 drop [wq, wk]
```

**F6. All-gather mlp (DP)**
```
{0,2}: GPU0 w1 = 1 + GPU2 w2 = .5    → [1, .5]
{1,3}: GPU1 w1 = 2 + GPU3 w2 = .25   → [2, .25]
```

**F7. MLP compute**
```
                 rep0: GPU0 | GPU1             rep1: GPU2 | GPU3
u = w1·h         [2, 1.25]  | [4, 2.5]         [1, 1]     | [2, 2]
relu(u)          [2, 1.25]  | [4, 2.5]         [1, 1]     | [2, 2]
w2·relu          [1, .625]  | [1, .625]        [.5, .5]   | [.5, .5]
  ── TP AR ──→   mlp = [2, 1.25]               mlp = [1, 1]
y = h + mlp      [4, 2.5]                      [2, 2]
```

**F8. Free mlp**
```
GPU0, GPU1 drop w2        GPU2, GPU3 drop w1
```

**F9. LM head and CE (root U still gathered)**
```
                 rep0: GPU0 z_A | GPU1 z_B             rep1: GPU2 z_A | GPU3 z_B
logits           [2, 1.25] | [−2, −1.25]               [1, 1] | [−1, −1]
── TP AR max ──  [2, 1.25]                             [1, 1]
── TP AR Σexp ─  tok0 1.018   tok1 1.082               1.135, 1.135
target logit     tok0 z_B = −2   tok1 z_A = 1.25       tok0 z_B = −1   tok1 z_A = 1
loss/tok         4.018, .079                           2.127, .127
L                2.049                                 1.127
probs            p_A = [.982, .924]  p_B = [.018, .076]   p_A = [.881, .881]  p_B = [.119, .119]
```

### 9.3 Backward

**B1. LM head backward (root U gathered)**
```
                 rep0: GPU0 | GPU1                 rep1: GPU2 | GPU3
dz=(p−1hot)/2    [.491, −.038] | [−.491, .038]     [.440, −.060] | [−.440, .060]
dU = Σ dz·y      1.869 | −1.869                    .762 | −.762
dy partial=dz·U  [.245, −.019] | [.245, −.019]     [.220, −.030] | [.220, −.030]
  ── TP AR ──→   dy = [.491, −.038]                dy = [.440, −.060]
```
`dU` waits in the root unit's gradient buffer; the root's reduce-scatter happens at the end of backward.

**B2. All-gather mlp again (DP)**
```
{0,2} → [w1 = 1, w2 = .5]        {1,3} → [w1 = 2, w2 = .25]
```

**B3. MLP backward**
```
                 rep0: GPU0 | GPU1                  rep1: GPU2 | GPU3
dw2=Σdy·relu(u)  .935 | 1.869                       .381 | .762
du = dy·w2       [.245, −.019] | [.123, −.009]      [.220, −.030] | [.110, −.015]
dw1 = Σ du·h     .467 | .234                        .190 | .095
dh partial       [.245, −.019] | [.245, −.019]      [.220, −.030] | [.220, −.030]
  ── TP AR + residual ──→
                 dh = [.982, −.076]                 dh = [.881, −.119]
```

**B4. Free mlp params. B5. Reduce-scatter mlp grads (DP)**
```
{0,2}:        dw1     dw2
   GPU0      .467    .935
   GPU2      .190    .381
   avg       .329    .658    → GPU0 keeps dw1 = .329    GPU2 keeps dw2 = .658
{1,3}:
   GPU1      .234   1.869
   GPU3      .095    .762
   avg       .164   1.315    → GPU1 keeps dw1 = .164    GPU3 keeps dw2 = 1.315
full mlp gradient buffers freed ✗
```

**B6. All-gather attn again (DP)**
```
{0,2} → [0, 1, 1, .5]        {1,3} → [0, 1, 2, .25]
```

**B7. Attention backward**
```
                 rep0: GPU0 | GPU1                  rep1: GPU2 | GPU3
dwo = Σ dh·a     .925 | 1.850                       .381 | .762
da = dh·wo       [.491, −.038] | [.245, −.019]      [.440, −.060] | [.220, −.030]
dv               [.472, −.019] | [.236, −.009]      [.411, −.030] | [.205, −.015]
dp = da1·v       [−.038, −.019] | [−.038, −.019]    [−.030, −.030] | same
ds               [−.005, .005] | [−.005, .005]      [0, 0] | [0, 0]
dq1 = ds·k       −.002 | −.002                      0 | 0
dk = ds·q1       [0, 0] | [0, 0]                    [0, 0] | [0, 0]
dwv = Σ dv·x     .463 | .231                        .190 | .095
dwq              −.001 | −.001                      0 | 0
dwk              0 | 0                              0 | 0
dx partial       [.472, −.019] | [.472, −.019]      [.411, −.030] | [.411, −.030]
  ── TP AR + residual ──→
                 dx = [1.926, −.114]                dx = [1.702, −.179]
```

**B8. Free attn params. B9. Reduce-scatter attn grads (DP)**
```
{0,2}:        dwq     dwk    dwv    dwo
   GPU0     −.001      0    .463   .925
   GPU2         0      0    .190   .381
   avg     −.0006      0    .327   .653
   → GPU0 keeps [dwq −.0006, dwk 0]     GPU2 keeps [dwv .327, dwo .653]
{1,3}:
   GPU1     −.001      0    .231  1.850
   GPU3         0      0    .095   .762
   avg     −.0006      0    .163  1.306
   → GPU1 keeps [−.0006, 0]             GPU3 keeps [.163, 1.306]
```

**B10. Embedding backward (local)**
```
GPU0  E_A ← tok0: 1.926       GPU1  E_B ← tok1: −.114
GPU2  E_A: 0 (no A tokens)    GPU3  E_B ← tok0, tok1: 1.523
```

**B11. Reduce-scatter root grads (DP), then free root params**
```
{0,2}:        dE      dU
   GPU0     1.926   1.869
   GPU2         0    .762
   avg       .963   1.315    → GPU0 keeps dE = .963    GPU2 keeps dU = 1.315
{1,3}:
   GPU1     −.114  −1.869
   GPU3     1.523   −.762
   avg       .705  −1.315    → GPU1 keeps dE = .705    GPU3 keeps dU = −1.315
```

### 9.4 Optimizer step (each GPU updates only its resident shard)

```
lr = .1, m = g on step 1
GPU0  [E_A   wq     wk  w1  ]   [1   0   1   1  ]
        m = [.963  −.0006  0  .329]       → [.904  .0001  1  .967]
GPU2  [U_A   wv     wo  w2  ]   [.5  1   .5  .5 ]
        m = [1.315  .327  .653  .658]     → [.368  .967  .435  .434]
GPU1  [E_B   wq     wk  w1  ]   [.5  0   1   2  ]
        m = [.705  −.0006  0  .164]       → [.430  .0001  1  1.984]
GPU3  [U_B   wv     wo  w2  ]   [−.5 2   .25 .25]
        m = [−1.315  .163  1.306  1.315]  → [−.368  1.984  .119  .118]

no all-gather: params stay sharded; the next forward's F1/F3/F6 gathers them
```

These are the same updated values as Sections 4 and 7, only distributed differently.

### 9.5 Communication log for one step

```
#    phase  group  op           payload
F1   fwd    DP     all-gather   root [E, U]
F2   fwd    TP     AR           embed x
F3   fwd    DP     all-gather   attn
F4   fwd    TP     AR           attn out
F6   fwd    DP     all-gather   mlp
F7   fwd    TP     AR           mlp out
F9   fwd    TP     AR ×3        CE
B1   bwd    TP     AR           dy
B2   bwd    DP     all-gather   mlp
B3   bwd    TP     AR           dh
B5   bwd    DP     RS           mlp grads
B6   bwd    DP     all-gather   attn
B7   bwd    TP     AR           dx
B9   bwd    DP     RS           attn grads
B11  bwd    DP     RS           root grads
```

### 9.6 Memory per GPU

```
                  resident   peak params                     grads   momentum
                  params     (during F4 / B7)
ZeRO-2 + TP         8          8                               4        4
FSDP + TP           4          7                               4        4
                               = root 2 + attn 4 + mlp shard 1
```

---

## 10. ZeRO-3 / FSDP + TP + Expert Parallelism

The final configuration combines everything: dense parameters are TP-sharded and FSDP-sharded, experts are TP-sharded and EP-sharded, and tokens move between expert hosts through all-to-all. The math and final weights are the same as Sections 5 and 8.

### 10.1 Setup

```
            TP0     TP1
DP0:        GPU0    GPU1    ids [A,B]   hosts Expert 0
DP1:        GPU2    GPU3    ids [B,B]   hosts Expert 1
TP {0,1} {2,3}    DP = EP {0,2} {1,3}    expert-DP = 1

FSDP units per TP shard:
unit      params            DP0 shard     DP1 shard
root      [E, U]            E             U
attn      [wq wk wv wo]     wq wk         wv wo
router    [r0 r1 b0 b1]     r0 r1         b0 b1     (TP-replicated)
experts   [w1 w2]           expert-DP = 1 → NOT sharded, always resident

RESIDENT:
GPU0: E_A = 1    | wq = 0  wk = 1    | r0 = 1  r1 = 0     | E0 tp0  w1 = 1  w2 = .5
GPU2: U_A = .5   | wv = 1  wo = .5   | b0 = 0  b1 = 1.5   | E1 tp0  w1 = 1  w2 = .25
GPU1: E_B = .5   | wq = 0  wk = 1    | r0 = 1  r1 = 0     | E0 tp1  w1 = 2  w2 = .25
GPU3: U_B = −.5  | wv = 2  wo = .25  | b0 = 0  b1 = 1.5   | E1 tp1  w1 = 1  w2 = .25
```

### 10.2 Forward

**F1. All-gather root (DP); kept through backward**
```
{0,2} → [E_A = 1, U_A = .5]      {1,3} → [E_B = .5, U_B = −.5]
```

**F2. Embedding**
```
rep0: GPU0 [1, 0] | GPU1 [0, .5]     ── TP AR ──→ x = [1, .5]
rep1: GPU2 [0, 0] | GPU3 [.5, .5]    ── TP AR ──→ x = [.5, .5]
```

**F3. All-gather attn**
```
{0,2} → [wq 0, wk 1, wv 1, wo .5]     {1,3} → [0, 1, 2, .25]
```

**F4. Attention compute**
```
                 rep0: GPU0 | GPU1             rep1: GPU2 | GPU3
q                [0, 0]     | [0, 0]           [0, 0]     | [0, 0]
k                [1, .5]    | [1, .5]          [.5, .5]   | [.5, .5]
v                [1, .5]    | [2, 1]           [.5, .5]   | [1, 1]
p                [.5, .5]   | [.5, .5]         [.5, .5]   | [.5, .5]
a                [1, .75]   | [2, 1.5]         [.5, .5]   | [1, 1]
o = wo·a         [.5, .375] | [.5, .375]       [.25, .25] | [.25, .25]
  ── TP AR ──→   attn = [1, .75]               attn = [.5, .5]
h                [2, 1.25]                     [1, 1]
```

**F5. Free attn. F6. All-gather router (DP; same on both TP ranks)**
```
{0,2}: GPU0 [r0 = 1, r1 = 0] + GPU2 [b0 = 0, b1 = 1.5]  → [1, 0, 0, 1.5]
{1,3}: same                                             → [1, 0, 0, 1.5]
```

**F7. Routing (local)**
```
tok  h      logits = r·h + b    probs            → expert   gate
t0   2      [2, 1.5]            [.622, .378]     → E0       .622
t1   1.25   [1.25, 1.5]         [.438, .562]     → E1       .562
t2   1      [1, 1.5]            [.378, .622]     → E1       .622
t3   1      [1, 1.5]            [.378, .622]     → E1       .622
```

**F8. Free router. F9. Dispatch all-to-all (EP)**
```
GPU0 → GPU2: t1 (h = 1.25)       GPU1 → GPU3: t1 (h = 1.25)
E0 hosts (GPU0, 1): [t0]         E1 hosts (GPU2, 3): [t1, t2, t3]
```

**F10. Experts (resident; no all-gather)**
```
E0, t0 (h = 2):       GPU0 (w1=1, w2=.5)     GPU1 (w1=2, w2=.25)
  u                   2                      4
  relu                2                      4
  w2·relu             1                      1
    ── TP AR ──→ out_t0 = 2

E1, [t1, t2, t3] (h = [1.25, 1, 1]):
                      GPU2 (w1=1, w2=.25)    GPU3 (w1=1, w2=.25)
  u                   [1.25, 1, 1]           [1.25, 1, 1]
  w2·relu             [.3125, .25, .25]      [.3125, .25, .25]
    ── TP AR ──→ out = [.625, .5, .5]
```

**F11. Combine all-to-all, then gated residual**
```
GPU2 → GPU0: out_t1 = .625       GPU3 → GPU1: same
y = h + gate·out:
  t0  2 + .622·2 = 3.245         t1  1.25 + .562·.625 = 1.601
  t2  1 + .622·.5 = 1.311        t3  1 + .622·.5 = 1.311
```

**F12. LM head and CE (root U gathered)**
```
                 rep0: GPU0 z_A | GPU1 z_B             rep1: GPU2 z_A | GPU3 z_B
logits           [1.622, .801] | [−1.622, −.801]       [.656, .656] | [−.656, −.656]
Σexp             tok0 1.039   tok1 1.202               1.270, 1.270
loss/tok         3.283 (B), .184 (A)                   1.550 (B), .239 (A)
L                1.733                                 .894
probs            p_A = [.962, .832]  p_B = [.038, .168]   p_A = [.788, .788]  p_B = [.212, .212]
```

### 10.3 Backward

**B1. Head backward**
```
                 rep0: GPU0 | GPU1                 rep1: GPU2 | GPU3
dz               [.481, −.084] | [−.481, .084]     [.394, −.106] | [−.394, .106]
dU               1.427 | −1.427                    .377 | −.377
dy partial       [.241, −.042] | same              [.197, −.053] | same
  ── TP AR ──→   dy: t0 .481   t1 −.084            dy: t2 .394   t3 −.106
```

**B2. All-gather router again**
```
{0,2}, {1,3} → [r0 = 1, r1 = 0, b0 = 0, b1 = 1.5]
```

**B3. MoE backward on the token owner (local)**
```
tok  d_out = dy·gate   d_gate = dy·out   dlogit [E0, E1]    dh_router = dlogit·r
t0   .300              .962              [.226, −.226]      .226
t1   −.047             −.052             [.013, −.013]      .013
t2   .245              .197              [−.046, .046]      −.046
t3   −.066             −.053             [.013, −.013]      .013

router grads (Σ dlogit·h, Σ dlogit):
              dr0     dr1     db0     db1
  rep0       .469   −.469    .239   −.239    (GPU0, GPU1 identical)
  rep1      −.034    .034   −.034    .034    (GPU2, GPU3 identical)
```

**B4. Free router params. B5. Reduce-scatter router grads (DP)**
```
{0,2}:      dr0     dr1     db0     db1
   GPU0    .469   −.469    .239   −.239
   GPU2   −.034    .034   −.034    .034
   avg     .217   −.217    .103   −.103
   → GPU0 keeps [dr0 .217, dr1 −.217]    GPU2 keeps [db0 .103, db1 −.103]
{1,3}: identical → GPU1 [.217, −.217]    GPU3 [.103, −.103]
```

**B6. Dispatch-grads all-to-all (EP)**
```
GPU0 → GPU2: d_out_t1 = −.047      GPU1 → GPU3: same
```

**B7. Expert backward (resident params; no gather, no reduce-scatter)**
```
E0, t0 (d_out .300, h 2):
                       GPU0 (w1=1, w2=.5)    GPU1 (w1=2, w2=.25)
  dw2 = d_out·relu     .599                  1.198
  du = d_out·w2        .150                  .075
  dw1 = du·h           .300                  .150
  dh partial           .150                  .150
    ── TP AR ──→ dh_exp_t0 = .300

E1, [t1, t2, t3] (d_out [−.047, .245, −.066], h [1.25, 1, 1]):
                       GPU2                  GPU3 (identical)
  dw2 = Σ d_out·relu   −.059 + .245 − .066 = .120
  du = d_out·.25       [−.012, .061, −.017]
  dw1 = Σ du·h         −.015 + .061 − .017 = .030
  dh partial           [−.012, .061, −.017]
    ── TP AR ──→ dh_exp = [−.024, .123, −.033]

expert grads ×½ (loss / DP), stay local:
  GPU0 E0 tp0 [.150, .300]     GPU1 E0 tp1 [.075, .599]
  GPU2 E1 tp0 [.015, .060]     GPU3 E1 tp1 [.015, .060]
```

**B8. Combine-grads all-to-all (EP)**
```
GPU2 → GPU0: dh_exp_t1 = −.024      GPU3 → GPU1: same
dh = dy + dh_exp + dh_router
  t0  .481 + .300 + .226 = 1.007      t1  −.084 − .024 + .013 = −.095
  t2  .394 + .123 − .046 = .470       t3  −.106 − .033 + .013 = −.127
```

**B9. All-gather attn again**
```
{0,2} → [0, 1, 1, .5]      {1,3} → [0, 1, 2, .25]
```

**B10. Attention backward**
```
                 rep0 dh = [1.007, −.095]           rep1 dh = [.470, −.127]
                 GPU0 | GPU1                        GPU2 | GPU3
dwo = Σ dh·a     .936 | 1.872                       .172 | .344
da = dh·wo       [.504, −.047] | [.252, −.024]      [.235, −.063] | [.118, −.032]
dv               [.480, −.024] | [.240, −.012]      [.203, −.032] | [.102, −.016]
dp = da1·v       [−.047, −.024] | same              [−.032, −.032] | same
ds               [−.006, .006] | same               [0, 0] | [0, 0]
dq1              −.003 | −.003                      0 | 0
dwv              .468 | .234                        .086 | .043
dwq              −.0015 | −.0015                    0 | 0
dwk              0 | 0                              0 | 0
dx partial       [.480, −.024] | same               [.203, −.032] | same
  ── TP AR + residual ──→
                 dx = [1.967, −.142]                dx = [.877, −.190]
```

**B11. Free attn params. B12. Reduce-scatter attn grads (DP)**
```
{0,2}:        dwq     dwk    dwv    dwo
   GPU0    −.0015      0    .468   .936
   GPU2         0      0    .086   .172
   avg     −.0008      0    .277   .554
   → GPU0 keeps [−.0008, 0]     GPU2 keeps [.277, .554]
{1,3}:
   GPU1    −.0015      0    .234  1.872
   GPU3         0      0    .043   .344
   avg     −.0008      0    .139  1.108
   → GPU1 keeps [−.0008, 0]     GPU3 keeps [.139, 1.108]
```

**B13. Embedding backward**
```
GPU0  E_A ← t0: 1.967       GPU1  E_B ← t1: −.142
GPU2  E_A: 0                GPU3  E_B ← t2, t3: .687
```

**B14. Reduce-scatter root grads (DP), then free root**
```
{0,2}:        dE      dU
   GPU0     1.967   1.427
   GPU2         0    .377
   avg       .983    .902    → GPU0 keeps dE = .983    GPU2 keeps dU = .902
{1,3}:
   GPU1     −.142  −1.427
   GPU3      .687   −.377
   avg       .273   −.902    → GPU1 keeps dE = .273    GPU3 keeps dU = −.902
```

### 10.4 Optimizer step (resident shards only)

```
lr = .1, m = g
GPU0  root E_A    1     m .983    → .902
      attn wq     0     m −.0008  → .0001
      attn wk     1     m 0       → 1
      router r0   1     m .217    → .978
      router r1   0     m −.217   → .022
      E0 tp0 w1   1     m .150    → .985
      E0 tp0 w2   .5    m .300    → .470
GPU2  root U_A    .5    m .902    → .410
      attn wv     1     m .277    → .972
      attn wo     .5    m .554    → .445
      router b0   0     m .103    → −.010
      router b1   1.5   m −.103   → 1.510
      E1 tp0 w1   1     m .015    → .9985
      E1 tp0 w2   .25   m .060    → .244
GPU1  root E_B    .5    m .273    → .473
      attn wq     0     m −.0008  → .0001
      attn wk     1     m 0       → 1
      router r0   1     m .217    → .978
      router r1   0     m −.217   → .022
      E0 tp1 w1   2     m .075    → 1.993
      E0 tp1 w2   .25   m .599    → .190
GPU3  root U_B    −.5   m −.902   → −.410
      attn wv     2     m .139    → 1.986
      attn wo     .25   m 1.108   → .139
      router b0   0     m .103    → −.010
      router b1   1.5   m −.103   → 1.510
      E1 tp1 w1   1     m .015    → .9985
      E1 tp1 w2   .25   m .060    → .244

no post-step all-gather
```

### 10.5 Communication log for one step

```
#    phase  group  op           payload
F1   fwd    DP     all-gather   root [E, U]
F2   fwd    TP     AR           embed x
F3   fwd    DP     all-gather   attn
F4   fwd    TP     AR           attn out
F6   fwd    DP     all-gather   router
F9   fwd    EP     all-to-all   dispatch t1
F10  fwd    TP     AR           expert out
F11  fwd    EP     all-to-all   combine t1
F12  fwd    TP     AR ×3        CE
B1   bwd    TP     AR           dy
B2   bwd    DP     all-gather   router
B5   bwd    DP     RS           router grads
B6   bwd    EP     all-to-all   d_out t1
B7   bwd    TP     AR           dh_exp
B8   bwd    EP     all-to-all   dh_exp t1
B9   bwd    DP     all-gather   attn
B10  bwd    TP     AR           dx
B12  bwd    DP     RS           attn grads
B14  bwd    DP     RS           root grads
```

### 10.6 Memory per GPU

```
                      resident        peak params                   grads   momentum
                      dense+expert    (during F4 / B10)
ZeRO-2 + TP + EP      10+2 = 12       12                            7       7
FSDP + TP + EP         5+2 = 7        root 2 + attn 4 +             7       7
                                      router shard 2 + experts 2 = 10
```

---

## 11. Side-by-Side Comparison

### 11.1 The same update everywhere

For a given model variant, every ZeRO stage produces exactly the same new weights; only their location differs. Across variants, the embedding and LM head (which are split by vocabulary, not factored) match exactly:

| Quantity | DP-only model (Sec. 3, 6) | TP model (Sec. 4, 7, 9) |
|---|---|---|
| Embedding `[E_A, E_B]` | `[.904, .430]` | TP0 holds `.904`, TP1 holds `.430` |
| LM head `[U_A, U_B]` | `[.368, −.368]` | TP0 holds `.368`, TP1 holds `−.368` |

Attention and MLP weights are not comparable one-to-one between the DP-only and TP models, because the TP model factors them across two heads and two MLP columns with different values. The forward outputs are identical before the step, but one SGD step moves each factor by its own gradient. The appendix script checks each variant against its own global loss.

### 11.2 Memory per GPU (values)

**Dense model (16 params in TP form, 10 in DP-only form)**

| Configuration | GPUs | Params | Grads | Momentum | Peak params |
|---|---|---|---|---|---|
| DDP | 2 | 10 | 10 | 10 | 10 |
| ZeRO-1 | 2 | 10 | 10 | 5 | 10 |
| ZeRO-2 | 2 | 10 | 5 | 5 | 10 |
| ZeRO-1 + TP2 | 4 | 8 | 8 | 4 | 8 |
| ZeRO-2 + TP2 | 4 | 8 | 4 | 4 | 8 |
| FSDP + TP2 | 4 | 4 | 4 | 4 | 7 |

**MoE model (24 params)**

| Configuration | GPUs | Params (dense + expert) | Grads | Momentum | Peak params |
|---|---|---|---|---|---|
| ZeRO-1 + TP2 (no EP) | 4 | 14 | 14 | 7 | 14 |
| ZeRO-1 + TP2 + EP2 | 4 | 10 + 2 = 12 | 12 | 5 + 2 = 7 | 12 |
| ZeRO-2 + TP2 + EP2 | 4 | 10 + 2 = 12 | 5 + 2 = 7 | 5 + 2 = 7 | 12 |
| FSDP + TP2 + EP2 | 4 | 5 + 2 = 7 | 5 + 2 = 7 | 5 + 2 = 7 | 10 |

At this tiny scale the "peak params" column barely improves under FSDP, because one gathered unit is a large fraction of the model. In a real model with dozens of layers, peak parameter memory under FSDP is the resident shard plus about two gathered units (the current one and the prefetched next one).

### 11.3 Data-parallel communication per step

Let `Ψ` be the number of dense parameters in one TP shard.

| Stage | Gradient sync | Parameter sync | Total DP volume |
|---|---|---|---|
| DDP | all-reduce (= RS + AG) | none | 2Ψ |
| ZeRO-1 | RS | AG after step | 2Ψ |
| ZeRO-2 | RS (bucketed during bwd) | AG after step | 2Ψ |
| ZeRO-3 / FSDP | RS (per unit during bwd) | AG before fwd use + AG before bwd use | 3Ψ (1.5×) |

Expert parameters add communication only when expert-DP > 1, in which case the same pattern repeats over the expert-DP group.

### 11.4 Where every collective happens

| Collective | Group | ZeRO-1 | ZeRO-2 | FSDP | Triggered by |
|---|---|---|---|---|---|
| AR of partial outputs | TP | ✓ | ✓ | ✓ | row-parallel layers, vocab-parallel embedding |
| AR of input grads | TP | ✓ | ✓ | ✓ | column-parallel layers in backward |
| AR of max / Σexp / target | TP | ✓ | ✓ | ✓ | vocab-parallel cross-entropy |
| All-to-all ×2 fwd, ×2 bwd | EP | ✓ | ✓ | ✓ | MoE dispatch and combine |
| RS of grads | DP | once, end of bwd | per bucket, during bwd | per unit, during bwd | ZeRO |
| AG of params | DP | after optimizer | after optimizer | before each unit's fwd and bwd | ZeRO |

### 11.5 What each GPU owns after one step (FSDP + TP + EP)

```
GPU0 (dp0, tp0):  E_A  wq  wk  r0  r1  | Expert 0 TP-shard 0 [w1 w2]
GPU1 (dp0, tp1):  E_B  wq  wk  r0  r1  | Expert 0 TP-shard 1 [w1 w2]
GPU2 (dp1, tp0):  U_A  wv  wo  b0  b1  | Expert 1 TP-shard 0 [w1 w2]
GPU3 (dp1, tp1):  U_B  wv  wo  b0  b1  | Expert 1 TP-shard 1 [w1 w2]
```

Each GPU stores the parameter, gradient and momentum for exactly these values, and nothing else at rest.

---

## 12. Practical Notes for Real Systems

**Optimizer state dominates.** With Adam and mixed precision, each parameter carries fp32 `m`, fp32 `v` and an fp32 master copy: about 12 bytes, versus about 4 bytes for bf16 weights plus bf16 grads. On 8 DP ranks, ZeRO-1 alone cuts the 12 bytes to 1.5 bytes per parameter, which is why ZeRO-1 recovers most of the achievable memory for relatively little complexity.

**Gradient accumulation favors ZeRO-1.** ZeRO-2 and FSDP must reduce-scatter gradients every microbatch (otherwise there is nowhere to accumulate a shard), while ZeRO-1 accumulates full local gradients and syncs once. With pipeline parallelism and many microbatches, ZeRO-1 is often the better choice.

**Buckets and contiguous buffers.** Real frameworks use gradient buckets of roughly 25–50 MB, so the transient bucket memory under ZeRO-2 is negligible and savings approach the full `(DP − 1)/DP` of gradient memory. Whether the peak actually drops depends on the implementation: Megatron's distributed optimizer and DeepSpeed stage 2 differ in whether a full contiguous gradient buffer is allocated up front.

**FSDP sharding granularity.** FSDP1 flattens each unit into one buffer and splits it evenly, padding when the size is not divisible by the DP size. FSDP2 shards each parameter along dimension 0 instead. In both cases an unlucky unit size leaves some ranks holding padding.

**TP-replicated parameters under sequence parallelism.** LayerNorm weights, biases and MoE routers are replicated across TP. With sequence parallelism, each TP rank computes only a partial gradient for them, so they need a TP all-reduce before the DP reduce-scatter. Sequence parallelism also turns each TP all-reduce into a reduce-scatter plus an all-gather so that LayerNorm and dropout activations are sharded too.

**Expert-DP.** Expert parameters are replicated across `DP × TP / (EP × expert-TP)` ranks. In this report that number is 1, so expert gradients needed no DP synchronization at all. At scale it is usually larger (for example 64 GPUs with TP 8, DP 8, EP 4 gives expert-DP 2), and experts get their own ZeRO/FSDP group, separate from the dense one.

**Duplicate all-to-all across TP.** In the examples, GPU0 and GPU1 hold identical tokens, so both send the same token through the all-to-all. Frameworks avoid this with sequence parallelism or by decoupling expert-TP from attention-TP (Megatron's "MoE parallel folding").

**Load balancing.** Expert 1 received 3 of 4 tokens while Expert 0 received 1. Real MoE training adds an auxiliary load-balancing loss (and often capacity limits) to prevent this imbalance from stalling the all-to-all.

**Tied embeddings.** Many LLMs tie the embedding and LM head. The gradient then accumulates from both uses before the DP reduction, and with pipeline parallelism an extra all-reduce between the first and last stage is needed.

---

## 13. Appendix: Verification Script

Every gradient and updated weight in this report can be reproduced with the script below (plain Python, no dependencies). It computes the gradient of the **global** loss (mean over both replicas) by central finite differences and applies one SGD-momentum step with `m = g`. Values are rounded to 3 decimals in the report; the script prints 4.

```python
"""Reproduce every number in the report via finite differences (float64)."""
import copy, math

def attention(x, wq, wk, wv):
    q = [wq * t for t in x]; k = [wk * t for t in x]; v = [wv * t for t in x]
    s = [q[1] * k[0], q[1] * k[1]]
    e = [math.exp(z - max(s)) for z in s]; p = [z / sum(e) for z in e]
    return [v[0], p[0] * v[0] + p[1] * v[1]]          # causal: tok0 self, tok1 both

def ce(y, U, tgt):
    L = 0.0
    for i in range(2):
        z = [y[i] * u for u in U]; m = max(z)
        L += math.log(sum(math.exp(t - m) for t in z)) + m - z[tgt[i]]
    return L / 2

def dense(P, ids, tgt):                                # Variant 1 and Variant 2 (TP)
    x = [P["E"][i] for i in ids]
    attn = [sum(P["wo"][t] * attention(x, P["wq"][t], P["wk"][t], P["wv"][t])[i]
                for t in range(len(P["wo"]))) for i in range(2)]
    h = [x[i] + attn[i] for i in range(2)]
    mlp = [sum(P["w2"][t] * max(0, P["w1"][t] * h[i]) for t in range(len(P["w1"]))) for i in range(2)]
    return ce([h[i] + mlp[i] for i in range(2)], P["U"], tgt)

def moe(P, ids, tgt):                                   # Variant 3 (TP + MoE)
    x = [P["E"][i] for i in ids]
    attn = [sum(P["wo"][t] * attention(x, P["wq"][t], P["wk"][t], P["wv"][t])[i]
                for t in range(2)) for i in range(2)]
    h = [x[i] + attn[i] for i in range(2)]
    y = []
    for i in range(2):
        lg = [P["r"][e] * h[i] + P["b"][e] for e in range(2)]
        m = max(lg); ex = [math.exp(z - m) for z in lg]; pr = [z / sum(ex) for z in ex]
        e = 0 if lg[0] >= lg[1] else 1
        out = sum(P["x_w2"][e][t] * max(0, P["x_w1"][e][t] * h[i]) for t in range(2))
        y.append(h[i] + pr[e] * out)
    return ce(y, P["U"], tgt)

DATA = [([0, 1], [1, 0]), ([1, 1], [1, 0])]

def step(P, f, lr=0.1):
    """Global loss = mean over replicas; SGD momentum step 1 (m = g)."""
    loss = lambda Q: sum(f(Q, *d) for d in DATA) / len(DATA)
    out = copy.deepcopy(P)
    for key, val in P.items():
        idxs = ([(i,) for i in range(len(val))] if not isinstance(val[0], list)
                else [(i, j) for i in range(len(val)) for j in range(len(val[i]))])
        for idx in idxs:
            def bump(Q, d):
                ref = Q[key]
                for k in idx[:-1]: ref = ref[k]
                ref[idx[-1]] += d
            Qp = copy.deepcopy(P); bump(Qp, 1e-6); Qm = copy.deepcopy(P); bump(Qm, -1e-6)
            g = (loss(Qp) - loss(Qm)) / 2e-6
            ref = out[key]
            for k in idx[:-1]: ref = ref[k]
            ref[idx[-1]] -= lr * g
            print(f"{key}{list(idx)}: grad {g:+.4f}  new {ref[idx[-1]]:+.4f}")
    return out

print("== Variant 1: DP-only model ==")
step(dict(E=[1, .5], wq=[0], wk=[1], wv=[1], wo=[1], w1=[1], w2=[1], U=[.5, -.5]), dense)
print("\n== Variant 2: TP model (index = TP rank) ==")
step(dict(E=[1, .5], wq=[0, 0], wk=[1, 1], wv=[1, 2], wo=[.5, .25],
          w1=[1, 2], w2=[.5, .25], U=[.5, -.5]), dense)
print("\n== Variant 3: TP + MoE model (x_w*[expert][tp]) ==")
step(dict(E=[1, .5], wq=[0, 0], wk=[1, 1], wv=[1, 2], wo=[.5, .25], U=[.5, -.5],
          r=[1, 0], b=[0, 1.5], x_w1=[[1, 2], [1, 1]], x_w2=[[.5, .25], [.25, .25]]), moe)
```

**Output**
```
== Variant 1: DP-only model ==
E[0]: grad +0.9630  new +0.9037
E[1]: grad +0.7047  new +0.4295
wq[0]: grad -0.0012  new +0.0001
wk[0]: grad +0.0000  new +1.0000
wv[0]: grad +0.6530  new +0.9347
wo[0]: grad +0.6530  new +0.9347
w1[0]: grad +0.6577  new +0.9342
w2[0]: grad +0.6577  new +0.9342
U[0]: grad +1.3154  new +0.3685
U[1]: grad -1.3154  new -0.3685

== Variant 2: TP model (index = TP rank) ==
E[0]: grad +0.9630  new +0.9037
E[1]: grad +0.7047  new +0.4295
wq[0]: grad -0.0006  new +0.0001
wq[1]: grad -0.0006  new +0.0001
wk[0]: grad +0.0000  new +1.0000
wk[1]: grad +0.0000  new +1.0000
wv[0]: grad +0.3265  new +0.9674
wv[1]: grad +0.1632  new +1.9837
wo[0]: grad +0.6530  new +0.4347
wo[1]: grad +1.3059  new +0.1194
w1[0]: grad +0.3288  new +0.9671
w1[1]: grad +0.1644  new +1.9836
w2[0]: grad +0.6577  new +0.4342
w2[1]: grad +1.3154  new +0.1185
U[0]: grad +1.3154  new +0.3685
U[1]: grad -1.3154  new -0.3685

== Variant 3: TP + MoE model (x_w*[expert][tp]) ==
E[0]: grad +0.9833  new +0.9017
E[1]: grad +0.2725  new +0.4727
wq[0]: grad -0.0007  new +0.0001
wq[1]: grad -0.0007  new +0.0001
wk[0]: grad +0.0000  new +1.0000
wk[1]: grad +0.0000  new +1.0000
wv[0]: grad +0.2769  new +0.9723
wv[1]: grad +0.1385  new +1.9862
wo[0]: grad +0.5539  new +0.4446
wo[1]: grad +1.1078  new +0.1392
U[0]: grad +0.9023  new +0.4098
U[1]: grad -0.9023  new -0.4098
r[0]: grad +0.2174  new +0.9783
r[1]: grad -0.2174  new +0.0217
b[0]: grad +0.1026  new -0.0103
b[1]: grad -0.1026  new +1.5103
x_w1[0, 0]: grad +0.1498  new +0.9850
x_w1[0, 1]: grad +0.0749  new +1.9925
x_w1[1, 0]: grad +0.0150  new +0.9985
x_w1[1, 1]: grad +0.0150  new +0.9985
x_w2[0, 0]: grad +0.2996  new +0.4700
x_w2[0, 1]: grad +0.5991  new +0.1901
x_w2[1, 0]: grad +0.0601  new +0.2440
x_w2[1, 1]: grad +0.0601  new +0.2440
```
