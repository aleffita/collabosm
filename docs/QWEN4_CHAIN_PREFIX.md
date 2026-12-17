# Ordered integer evolution in the Qwen4 experiments

This is the mathematical and measurement companion to the [runtime handoff](QWEN4_NATIVE_HANDOFF.md). The central experiment asks what can be read, advanced and revised exactly from a state that depends on order. Three operations have different costs. Advancing a general state, recovering the entire path and reading one wall should be evaluated separately.

## Incidence and the clock

For an integer key $k$ and value $v$, let $u=(v,1)$ and $w=(k,-k\cdot v)$. The operator $T=I+uw^T$ has inverse $I-uw^T$ because $w^Tu=0$. Applying the events in chronological order gives $P=T_n\cdots T_1$. The coefficient linear in the event multipliers on input $(q,0)$ has top coordinates $\sum_i(k_i\cdot q)v_i$. Further terms run through increasing subsequences. Each internal contraction introduces $k_j\cdot(v_i-v_j)$ for $i<j$. Changing order can change the observable even when the first-order sum is fixed.

The affine clock is a separate observable of the same transitions. A cut stores a forward prefix and the later transport. If the middle changes from $T$ to $T'$, its contribution to the endpoint changes by $S(T'-T)P$. The [CPU specification](../src/collabosm/oz_chain/fold.py), [clock](../src/collabosm/oz_chain/clock.py), [CUDA implementation](../src/collabosm/oz_chain/transport.cu) and [cuts](../src/collabosm/oz_chain/cuts.cuh) distinguish an update from the initial build of those cuts. Recomputing a new suffix remains necessary if a later event depends on the new state.

## What makes the lattice word recoverable

For the event $a$ specialize to

$$
u_a=(a,\|a\|^2,1),\quad w_a=(-2a,1,\|a\|^2),\quad p_0=(0,1,1).
$$

Write $p=(x,r,m)$, $h_a=w_a^Tp$, and advance by $p'=p+h_a u_a$. Then

$$
h_b(p')=h_b(p)+h_a(p)\|a-b\|^2,\qquad
m'r'-\|x'\|^2=mr-\|x\|^2+h_a(p)^2.
$$

All reachable heights are positive. The last site satisfies $2|x'_i-m'a_i|<m'$ at every coordinate. Nearest-integer division therefore recovers the last site, with no ambiguous tie on a reachable state. Subtract its increment and stop at the known genesis. A repeated identical event adds the same increment each time. A count or the original events are unnecessary for this inverse. The state still grows in bit width, and the product of the coprime moduli must cover the signed interval before a unique integer read.

See the [unbounded reference](../src/collabosm/oz_chain/parabola.py), [device lift](../src/collabosm/oz_chain/lift.cuh), [reconstruction](../src/collabosm/oz_chain/recovery.cuh) and [inverse](../src/collabosm/oz_chain/peel.cuh). Reference directions and binary powering are chronological. The Lean path lists the most recent letter first.

## How much of the past is necessary?

A linear observation $\ell$ is positive after every admissible older word precisely when $\ell(p_0)>0$ and $\ell(u_a)\ge0$ at every admissible old site. Apply this test after pulling the observation back through the known suffix. Necessity is constructive. If a site has negative score, repeating it eventually defeats positivity. A separable quadratic minimum finds an adverse site on an integral box. [Wall implementation](../src/collabosm/oz_chain/walls.py).

For an integer normal $s$ consider $\operatorname{sgn}(s\cdot x-cm)$ for every integer threshold $c$. The most recent strictly unequal site decides, with equal sites passing the decision to the past, exactly for

$$
\sum_i\lfloor s_i^2/4\rfloor\le1.
$$

This admits every sign vector and one exceptional coordinate of magnitude two. Outside this class one can still use exact suffix tests or evaluate the full state. In one dimension $s=3$, $c=-1$ and the chronological sites $-1,0$ produce a tie at the endpoint despite a positive final site score. The [tile implementation](../src/collabosm/oz_chain/order.cuh) composes summaries before the threshold is chosen. Its memory bound is for this observation family.

## A compiled return with a genuine quadratic axis

Take two distinct sites $A,B$ and put $D=\|A-B\|^2$. On the column $(h_B,h_A)$, the actions are the two unipotent shears with upper or lower entry $D$. For any incoming state, if the height changes are $(u,v)$, the output displacement is $(u u_A+v u_B)/D$. Both divisions are exact and checked. Repeating an arbitrary compiled word $M$ uses binary powering in $\mathbb Z[t]/(t^2-\mathrm{tr}(M)t+1)$. The trace-two boundary needs no special division. The time bound counts ring operations, whose operand lengths can grow.

For the word `ABA` the return is $(1+D^2)I+DJ$ with

$$
J=\begin{pmatrix}0&D^2+2\\1&0\end{pmatrix},\qquad J^2=(D^2+2)I.
$$

At $D=1$ this produces the unit $2+\sqrt3$. The whole return admits integral Hyb4 coordinates for every positive $D$. The primitive axis does so exactly for odd $D$. [Reference implementation](../src/collabosm/oz_chain/pair.py) and [tests](../tests/test_oz_chain_pair.py) include arbitrary incoming histories, negative powers, parity, cuts and rejected lifts.

## Physical evidence on one L4

Sources are the [captured aggregate rows](evidence/oz-chain-l4-2026-12-16.json) and [Basalt CLI graph check](evidence/oz-geometry-checked-l4-2026-12-16.json). The selected capture has 32 windows, 12,324 events of width 512 and a longest window of 387. The order is the QSA selected-list order. Do not infer original token chronology from the list. The synthetic set has 13 windows and 5,122 events. Timings below are medians of seven measurements with resident inputs and outputs in the named experiment.

| Experiment | Result | Boundary of the measurement |
|---|---|---|
| Integral transport | 4,227,136 matrix coordinates across two rings matched ordered replay | Separate Basalt CLI graph branch, modulo $2^{32}$ and $3^{19}$ |
| Single internal edit | 40.960 and 52.224 µs versus 1,312.736 and 3,607.552 µs for replay | Each ring retained 25,362,816 bytes, first boundary costs 1,282.048 and 3,015.680 µs |
| Forward lift in `peel` | 8.856576 ms, 326 channels, 10,107 product bits | Conservative exponent 9,699, maximum observed width 7,420 bits |
| Endpoint-only GPU inverse | 22.864896 ms including the join, 6,309,888 symbols matched | No source reads, all 32 depths discovered. The 12.680192 ms join is already included |
| Synthetic inverse | 23.646208 ms, 677,896 refined walls, 2,622,464 symbols matched | 430 channels, maximum observed width 12,314 bits |
| Selected ordered signs | 90.112 µs tiled versus 205.824 µs direct, 18,929,664 matches | 512 Walsh characters at every prefix and three threshold choices |
| Synthetic ordered signs | 51.200 µs versus 271.360 µs, 7,867,392 matches | Includes runs of 512 events and 76,724 crossings between tiles |

On the selected set 3,033 of 3,037 zero final character values had a nonzero historical answer. Keeping the backward direction changes real decisions. The 2.28× ratio concerns only the sign reader. Neither the sign decision nor the inverse reproduces the deployed language model's floating attention logits by itself. See [the broader baseline](QWEN4_H32_HANDOFF.md) for serving metrics.

The older scaled controls are retained independently in [K8V5](../src/collabosm/oz_chain/k8v5.py), [attention](../src/collabosm/oz_chain/attention.py) and [T8](../src/collabosm/oz_chain/t8.py). A rounded cosine of one million ppm still allowed a 16-unit Q24 maximum difference. The deferred 24-, 16- and 8-bit cuts avoided 0, 0 and 135 of 12,324 events. Projected ternary mean cosine was about 0.733. These are reasons to keep those controls separate.

## Reproduction and next checks

1. In the project WSL environment run `PYTHONPATH=src python -B -m pytest -q tests/test_oz_chain_pair.py`. The five tests use deterministic seeds and an arbitrary-precision oracle.
2. Read `--help` in [transport](../scripts/probe_oz_chain.py), [lift](../scripts/probe_oz_chain_lift.py), [adversarial walls](../scripts/probe_oz_chain_walls.py) and [order](../scripts/probe_oz_chain_order.py). The selected capture is external. Match its SHA-256 beginning `f044132b` before comparing. Raw token-level data, credentials and device binaries stay outside Git.
3. Match the experiment, not just the primitive. The `lift` and `peel` rows were acquired separately. The round trip with the original writes available has a different inverse from the endpoint-only measurement. The `turn` and `retro` rows use different choices of cut.
4. For model claims measure task quality, complete response time, visibility of past context and peak storage on the same prompts and resource envelope. The proposal to learn this geometry as a model transition remains an independent experiment.

The companion Lean sources live in the sibling checkout `riemann-hypothesis` under `src/Formalism/Convergence/Unified`. See `docs/chain-fold-geometry.md` there for theorem names, the chart convention and the exact dependency audit.
