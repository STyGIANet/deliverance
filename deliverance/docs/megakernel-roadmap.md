# Megakernel Roadmap: Ideas, Invariants, TODOs

Working document for improving the `deliverance` megakernel. It records what we want to try, why,
what must stay true while we do it, and what is still open.

- How the megakernel works: [README.md](../README.md)
- How to run and read the experiments: [persistent.md](persistent.md)
- History of the stream-based design: [decomposed-a2a-notes.md](decomposed-a2a-notes.md)

All paths are relative to `<MEGATRON_ROOT>`. Of the ideas below, idea 1 is implemented (inference only). The other circuit choices in idea 2 exist as evaluation options.

## Summary

| # | Idea | Status | Why |
|---|---|---|---|
| 1 | [Send a token once per GPU](#1-send-a-token-once-per-gpu) | **First**, forward pass works | 25-29% less full prefill time, 32-34% less kernel time |
| 2 | [Max-weight vs round-robin](#2-max-weight-vs-round-robin-evaluation) inside the megakernel | **Second**, measured | Choosing pairs by demand does not help here. The order of the circuits does, by 2-3% |
| 3 | [Weighted admission](#3-weighted-admission-dispatch-vs-combine) and segment timestamps | Shelved | A few percent at best in simulation |
| 4 | [Finer combine granularity](#4-finer-combine-granularity) | Maybe later | More than 4 segments gains 0-4% in simulation |
| 5 | [Link-aware decomposition](#5-link-aware-decomposition-research-direction) | Parked, separate project | 2-3% less full prefill time than max-weight on all five workloads |
| 6 | [Copy rate](#6-copy-rate) | Checked, nothing to fix | The copy loop is near the limit of the traffic pattern |
| 7 | [Better GEMM tiles](#7-better-gemm-tiles) | Parked | Removing 92% of expert compute did not change kernel time |
| 8 | [Barrier between circuits](#8-barrier-between-circuits) | Explore later | Max-weight wins with a barrier and strong skew, but not on our workloads |

Ideas 1 and 2 are the plan, in that order. Idea 3 is shelved. Ideas 4-8 are kept for reference and may never be pursued.

## Terms

- **Dispatch:** moves token rows from their home GPU to the GPU that owns the expert.
- **Combine** (called "return" in the code): moves expert outputs back to the home GPU.
- **Segment:** a slice of one matching, 1, 2 or 4 per matching. It is the unit of transfer.
- **Lane:** one transfer slot. A rank with 4 lanes can have 4 transfers in flight.
- **`S_i`, `R_i`:** rows rank `i` sends to, and receives from, other ranks in dispatch.
- **Load of rank `i`:** `S_i + R_i`. It sends `S_i` rows in dispatch and `R_i` rows in combine, so
  this is its total outgoing traffic. Its total incoming traffic is the same number.

## Invariants

A change that breaks one of these needs an explicit decision, recorded in the decision log.

**Design**

1. We borrow only the decomposition from the OCS paper: no barrier between matchings and no
   reconfiguration delay.
2. Routing is never changed. `D` is taken as the system produces it. Idea 1 sends each (token, GPU)
   pair once, so its matchings use distinct tokens (decided 2026-12-29).
3. The design stays testbed-agnostic. Topology and bandwidth enter only as optional inputs. With
   none given, the policy must still be well defined.

**Correctness**

4. Every rank computes the same decomposition from the same `counts`. Each off-diagonal
   (source, destination) pair is in exactly one matching.
5. Admission order may differ between ranks. Receivers wait on per-segment flags, never on an
   assumed arrival order.
6. A combine starts only after every FC2 tile of its segment has finished.
7. A dispatch never waits for a combine of the same layer. This is what rules out a circular wait.
8. If a lane is free and a transfer is eligible, something is admitted. A policy that holds
   transfers back (for example to respect link capacity) needs its own progress argument.
9. Scheduling must not change the result. Outputs stay bitwise equal to the static schedule, which
   calibration already checks.
10. `persistent_mw_serial` keeps all dispatches before all combines. It is the no-overlap control,
    so a new policy must not leak into it.

**Current implementation limits**

11. A rank's lanes always target different peers. Segments of one matching therefore go one after
    another.
12. At most 31 remote segments per layer, because one 32-lane warp tracks them. At 8 GPUs this
    caps us at 4 segments per matching.

**Evaluation**

13. Compare full-forward prefill time of the slowest rank, on the same batch.
14. Change one thing at a time. Keep the current `joint` policy available as the baseline.

## What we measured

Setup: Qwen3-30B-A3B, 8x RTX PRO 6000 Blackwell on PCIe Gen5, run
`local/prefill-20261228-121513` (commit `969ea53e5`). The kernel probes replay the real expert
counts of six layers with synthetic activations and one tuning: 64-row tiles, 4 pipeline stages,
4 stripes, 4 lanes, 4 segments. The probe scripts are not in the repo.

**Communication is the limit.** Times are ms per kernel, slowest rank. The bound is the busiest
link's bytes divided by its rate.

| Layer | Kernel | With ~92% of expert compute removed | Bound at 46 GB/s | Bound at 55 GB/s |
|---|---|---|---|---|
| gov_report 24 | 23.1 | 23.2 | 18.0 | 15.1 |
| gov_report 40 | 25.2 | 25.2 | 18.7 | 15.7 |
| qasper 24 | 9.7 | 9.8 | 7.4 | 6.2 |
| qasper 40 | 9.9 | 9.9 | 8.0 | 6.7 |
| mixed 24 | 6.9 | 7.0 | 5.0 | 4.2 |
| mixed 40 | 6.7 | 6.7 | 5.3 | 4.5 |

The bound ignores dependencies (a combine needs its compute, which needs its dispatch), so not all
of the gap can be recovered.

**Other findings**

- The busiest rank carries 1.24-1.57x the average load.
- `[testbed]` GPU pairs {0,1}, {2,3}, {4,5}, {6,7} appear to share one ~55 GB/s link per direction
  for cross-socket traffic. 0->4 and 1->5 together reach 55 GB/s; 0->4 and 2->6 reach 111. This is
  inferred from bandwidth tests, not from vendor documentation.
- `[testbed]` That shared link, not the GPU port, sets the bound in 42-67% of layers on the four
  LongBench workloads and in none on `mixed_short_long`.
- `[testbed]` Matchings ignore it: a single matching has between 0 and 8 cross-socket flows.

**Not known yet:** whether the gap comes from idle links, collisions on shared links, or a pile-up
of combines at the end. The traces in idea 2 answer part of this.

## Ideas

### 1. Send a token once per GPU

**Before:** a token routed to three experts on GPU 5 is sent to GPU 5 three times, and three outputs
come back. The home GPU then adds them up.

**Now:** send it once, with a list of its experts and router weights. GPU 5 runs the three experts,
adds up the weighted outputs and returns one row. Megatron's DeepEP path already works this way, so
this is not a novelty claim. The contribution stays the decomposition and the overlap.

**Two matrices**

- `U[s, d]`: distinct tokens rank `s` sends to rank `d`. This is the link work. It sets the
  matchings, the transfer sizes and the buffer offsets.
- `C[s, d, segment, expert]`: (token, expert) assignments. This is the compute work. It sets the GEMM
  tiles.

Building the matchings from `D` or from `U` made no real difference to kernel time (-1.7% to +0.9%
per workload). We use `U` because the offsets need it anyway.

**Mapping tokens to experts:** a list with one row index and one weight per assignment, about 0.15%
of the traffic. A bitmap would be smaller, but each GEMM tile needs "which rows does this expert
read", which the sorted list gives directly.

**Results** (2026-12-29, Qwen3-30B-A3B, 8 GPUs). Full prefill in ms, median of 16 forwards on the
slowest rank. "Once" sends each token once per GPU. Remote rows drop by 33-34%.

| Workload | Stock | Stock, once | TBO | TBO, once | Deliverance | Deliverance, once |
|---|---|---|---|---|---|---|
| gov_report | 2135 | 1490 | 1793 | 1130 | 1505 | **1081** |
| hotpotqa | 1858 | 1329 | 1597 | 1027 | 1368 | **984** |
| multi_news | 1865 | 1306 | 1572 | 1009 | 1284 | **940** |
| qasper | 829 | 584 | 735 | 548 | 604 | **426** |
| mixed | 650 | 446 | 611 | 510 | 437 | **327** |

Time saved by Deliverance over each baseline, when both send the same way:

| Workload | vs stock, per expert | vs stock, once | vs TBO, per expert | vs TBO, once |
|---|---|---|---|---|
| gov_report | 30% | 27% | 16% | **4%** |
| hotpotqa | 26% | 26% | 14% | **4%** |
| multi_news | 31% | 28% | 18% | **7%** |
| qasper | 27% | 27% | 18% | 22% |
| mixed | 33% | 27% | 29% | 36% |

- **The lead over TBO nearly disappears on the three longest workloads.** See below.
- Retuning the transfer settings for once-per-GPU sending changes full prefill by -0.8% to +0.2%, so
  the table keeps the original settings. Calibrate with the prefill method `calibrate_unique`.
- Preparation costs 0.21 ms per layer. It was about 1.1 ms before the native packing and planner.
- Data: `local/unique-fair-20261229`. In `full2`, the byte columns of `deliverance_unique` still
  count one row per expert. In `full3` they are correct.

**Where TBO's time goes** (ms per prefill, mean over ranks, everything sent once per GPU)

| | gov_report, TBO | gov_report, Deliverance | qasper, TBO | qasper, Deliverance |
|---|---|---|---|---|
| Attention | 259 | 209 | 170 | 67 |
| Communication hidden under attention | 162 | 0 | 80 | 0 |
| Communication hidden under experts | 258 | in the kernel | 128 | in the kernel |
| Communication not hidden | 472 | in the kernel | 182 | in the kernel |
| Kernel | - | 741 | - | 320 |

- On gov_report, TBO hides 162 ms of communication under attention. Deliverance hides none.
- Splitting the batch costs TBO extra work: about 70 ms on gov_report and 180 ms on qasper, against
  stock. On qasper this cancels most of what it hides, which is why Deliverance leads there.
- The probe slows TBO on qasper by about 8%, and the other runs by about 1%. Treat qasper as rough.
- Data and scripts: `local/unique-fair-20261229/timeline`.

**Where it lives:** [unique.py](../backend/unique.py) (count exchange, launch),
[unique_pack.cu](../backend/unique_pack.cu) (packing) and
[unique.cuh](../backend/unique.cuh) (lists and summing), compiled only with `-DDELIVERANCE_UNIQUE`.
Set `unique_tokens = True` on the dispatcher, or use the prefill method `deliverance_unique`.

**Correctness**

- Each segment carries complete tokens: every expert a token needs on that GPU is in the same
  segment. So a combine still depends on one segment only, and the flags do not change.
- [test_unique.py](../tests/test_unique.py) checks on the CPU that the packing computes exactly the
  direct sum, that every assignment is used once, and that both ends of every transfer agree.
- The same file compares the kernel with today's on 8 GPUs: six routings (random, hot, one GPU,
  uneven, an empty rank) and four kernel settings. The worst single token is within 0.5%.
- In full prefill, its first tokens agree with today's about as often as today's agree with
  themselves between runs.
- Final outputs cannot be compared bitwise. Today's reduction on the home GPU already changes in the
  last bits between runs, because BF16 additions happen in varying order. We compare against an FP32
  sum instead. In a check with random experts, the new order was slightly closer to it (3.3e-3
  against 3.6e-3 relative error).

**Baselines:** the prefill methods `stock_unique` and `tbo_prefill_unique` run the stock phases with the
same packing ([unique_alltoall.py](../unique_alltoall.py)). An 8-GPU test checks them against the exact
sum. `bvn` and `original_mw` do not have the change.

### 2. Max-weight vs round-robin (evaluation)

**Question:** how much of the gain comes from the max-weight decomposition, and how much from simply
overlapping communication with compute?

**Round-robin control:** in round `r`, rank `i` sends to rank `(i + r) mod P`. This also gives
`P - 1` matchings with each pair in exactly one, but it ignores `D`.

**Keep fixed:** the kernel, the tuning, the admission policy and the way matchings are ordered. Only
the matchings change.

The existing `bvn` control does not answer this, because it runs outside the megakernel.

**Results** (2026-12-30). Full prefill in ms, median of 16, everything sent once per GPU. "Round-robin"
sorts its rounds largest first, like max-weight. "Round-robin, oblivious"
keeps the plain order and ignores demand (`rotation` in the raw data).

| Workload | Max-weight | Round-robin | Round-robin, oblivious |
|---|---|---|---|
| gov_report | 1083 | 1080 (-0.2%) | 1093 (+1.0%) |
| hotpotqa | 976 | 986 (+1.1%) | 1033 (+5.8%) |
| multi_news | 937 | 939 (+0.3%) | 971 (+3.7%) |
| qasper | 424 | 424 (-0.1%) | 440 (+3.8%) |
| mixed | 327 | 319 (-2.7%) | 321 (-2.1%) |

- **The choice of matchings makes no clear difference here.**
- **Largest first does not help either** (correction, 2026-12-30). The same circuits in shuffled or
  smallest-first order are as fast: -3.2% to +1.3% kernel time against largest first, on three
  LongBench workloads. Only the plain order 1, 2, ... 7 is slow, by 2-6%, and by 8% on uniform demand.
  The cause is the shared cross-socket links: see the link test in idea 5.
- One reason: there is little to win. If every round waited for its largest transfer, round-robin
  would cost only 2-8% more than max-weight on these demands. The megakernel has no such barrier.
- Not explained: why max-weight is slower on `mixed`.
- The transfer settings were calibrated with max-weight.
- Methods: `deliverance_unique_round_robin` and `deliverance_unique_round_robin_oblivious`. Data:
  `local/decomposition-20261230`.

**Skew sweep** (2026-12-30). [skew.py](../skew.py) runs the real kernel on synthetic routing with
adjustable skew. Five patterns: uniform (the baseline), one hot GPU, uneven tokens per source, one preferred partner per
source, and a random bias per pair.

- Hot GPUs and uneven sources give max-weight nothing to win, even in theory: every matching contains
  one entry of the large row or column. Only skew between pairs does.
- With strong pair skew, round-robin would be up to 147% slower if every round waited for its largest
  transfer. In the kernel the two stay within about 3% at every point, with no trend.
- On uniform demand (24 samples), round-robin is on average equal to max-weight (-0.3%, standard error
  0.7%), but single samples range from about -5% to +4%. Treat smaller differences as noise.
- On the same uniform demand the oblivious order is 7.7% slower (standard error 0.5%).
- One transfer at a time (1 lane, 1 segment) shows no trend either. The reason is the missing barrier,
  not the number of lanes.
- So max-weight should matter only where rounds are synchronized, as with an optical switch. The
  barrier test in idea 8 confirms this for strong skew.
- Data: `local/skew-20261230`. One model shape, 8192 tokens per GPU, 3 seeds per point.

**Min cut** (2026-12-30). `[testbed]` [topology.py](../backend/topology.py) finds the cheapest split
of the GPUs into two equal halves, here the two sockets.

- `min_cut`: max-weight circuits inside both halves first (3), then max-weight circuits across the cut (4).
- `min_cut_overlap`: the same circuits, but alternating across and inside, starting with across.

Full prefill in ms, median of 16, against max-weight. Renumbered is described in idea 5.

| Workload | Max-weight | `min_cut` | `min_cut_overlap` | Renumbered |
|---|---|---|---|---|
| gov_report | 1084 | 1111 (+2.5%) | 1076 (-0.7%) | 1059 (-2.3%) |
| hotpotqa | 977 | 1024 (+4.8%) | 967 (-1.0%) | 956 (-2.2%) |
| multi_news | 937 | 955 (+1.8%) | 933 (-0.5%) | 918 (-2.1%) |
| qasper | 426 | 440 (+3.2%) | 422 (-1.0%) | 413 (-3.1%) |
| mixed | 329 | 321 (-2.3%) | 327 (-0.4%) | 319 (-3.1%) |

- Overlapping the two phases is what helps: 2-6% on the LongBench workloads with the same circuits.
- **Demand does not help in either half.** We swapped one half at a time between `min_cut_overlap` and
  renumbered (kernel time, 16 layers per workload). No swap clearly beats renumbered, and random pairs
  match or beat `min_cut_overlap` on all five workloads.
- Renumbered's own circuits sorted largest first are 0.8-5.5% slower, so the rotation order matters.
- Splitting each half again (numbering 0, 4, 2, 6, 1, 5, 3, 7) is within 2% of renumbered on LongBench
  and 10% slower on `mixed`. There, four GPUs send almost everything, and this numbering puts them next
  to each other. Transfers inside a half do not slow each other down, so there is nothing to gain here.
- Data: `local/min-cut-20261230` (`prefill`, `swap`, `recursive`).

**Traces** (2026-12-30). `[testbed]` Timestamps for every transfer, 8 layers per workload. The code is a
patch for a copy of the repo (`local/min-cut-20261230/trace/trace.patch`) and is not in the kernel.

- The speed of a GPU depends on what it sends at the same time. With four transfers in flight:

| Across sockets / inside | 1 / 3 | 2 / 2 | 3 / 1 | 4 / 0 |
|---|---|---|---|---|
| GB/s | 40 | 35 | 26 | 22 |

- Max-weight has three across for 32% of the time, renumbered for 24%.
- This mix explains about half of the gap to renumbered for max-weight and `min_cut` on LongBench, and
  almost none of it for `min_cut_overlap` or on `mixed`.
- **Not explained:** the rest of the gap. The suspect is several GPUs sending to one receiver. Time with
  six or more incoming transfers: 7% for renumbered, 10% for the others.

### 3. Weighted admission (dispatch vs combine)

**Today** (`admit` in [transport.cuh](../backend/transport.cuh)): a free lane takes the first
eligible dispatch in matching order. A combine is taken only if no dispatch is eligible. Nothing
looks at how loaded the peer is.

> **Shelved (2026-12-31).** In simulation, the scoring below ("busiest peer first") is slower than
> today, because all GPUs pick the same peers. Keeping matching order and using `w` only to choose
> between the next dispatch and the next combine gains a few percent at best.

**Proposal:** score every eligible transfer and take the highest.

```text
score(transfer) = load(peer) * (w if dispatch else 1)
ties: dispatch first, then matching order
```

A rank's own load is the same for all its candidates, so only the peer's load matters.

| `w` | Behaviour |
|---|---|
| 0 | Combine always first |
| 1 | Busiest peer first; dispatch only wins ties |
| **1.15** | Starting guess: a combine wins only if its peer is more than 15% busier |
| infinity | Dispatch always first, as today, but ordered by peer load instead of matching order |

**Why dispatch gets a bonus.** A late dispatch delays its compute and its combine. A late combine
delays nothing else inside the layer. Early dispatches also create the ready combines that keep the
links busy later.

**Why the bonus is not infinite.** The layer ends with its last combine. If combines pile up and all
target one GPU or one shared link, that link becomes the tail while the others sit idle.

**Accumulated combines.** Letting combines accumulate is useful because the scheduler can choose
among more of them and avoid a congested peer. ~We do not expect a bandwidth gain from merging them
into one large transfer: the bytes are the same, and smaller segments were faster in our runs.~ Merging into one larger transfer could raise the question of doing combine as an alltoallv. Though we don't expect a bandwidth gain from a decomposed transmission if we collect transfers.  

**First version:** `load` is fixed for the layer and computed by the planner from `counts`, which
every rank already has. Using live remaining load is a later step, because ranks would have to
share it.

**Experiment**

| Variant | Isolates |
|---|---|
| `joint` (today) | Baseline |
| Load order, `w` = infinity | Peer-load order vs matching order |
| Load order, `w` in {0, 1, 1.15, 1.5, 2} | Dispatch vs combine priority |

**Open questions**

- Is one `w` good for all workloads and layers, or must it be calibrated?
- Is static load enough, or does it go stale late in the layer?
- Should a dispatch count for less when its receiver already has a compute backlog?

#### Segment timestamps

Optionally record, per segment: when each transfer became eligible, was admitted, and finished, and
when its compute finished. Off by default, with no cost when off.

It should answer three questions for the busiest link: how long it is idle, why (nothing eligible,
or a collision), and how much of the layer is a combine-only tail.

Clocks differ between GPUs, so cross-GPU timelines need an alignment step. Per-rank idle time does
not.

### 4. Finer combine granularity

A combine waits for its whole segment, so smaller segments let combines start earlier.

- Allow more than 4 segments per matching. This means lifting invariant 12.
- Compute first the tiles that unlock the most urgent combine. This is where GEMM tiling can help:
  as a scheduling unit, not as faster compute.

### 5. Link-aware decomposition (research direction)

A matching assumes each GPU's port is the only limit. The generalization:

> Every transfer uses a set of links, and each round must respect the capacity of every link.

Ordinary matching is the special case where the only links are the GPU ports. The topology is an
input, so the method stays testbed-agnostic (invariant 3).

**Earlier attempt:** `joint_cut` (added in `47d975f0b`, removed in `969ea53e5`) reordered finished
matchings to balance traffic across groups of GPUs. It never changed what was inside a matching.

**Known cost:** `[testbed]` there are 32 directed cross-socket pairs and room for 4 full-rate flows
per round, so a decomposition that never shares a link needs at least 8 rounds instead of 7.

**Link test** (2026-12-30). `[testbed]` Kernel time of fixed circuit sets that ignore demand. "Renumbered"
is the plain order 1, 2, ... 7 with GPUs numbered 0, 4, 1, 5, 2, 6, 3, 7, so its circuits alternate
between all and no cross-socket traffic. Uniform is against the mean of 12 shuffled orders, the real
workloads (16 layers each) against max-weight.

| | Uniform | gov_report | hotpotqa | multi_news | qasper | mixed |
|---|---|---|---|---|---|---|
| Plain | +9.4% | +3.4% | +7.1% | +2.9% | +5.2% | -1.5% |
| Bunched cross-socket circuits | +5.0% | +3.2% | +4.1% | +3.0% | +4.0% | -3.5% |
| Spread cross-socket circuits | -3.0% | -1.1% | 0.0% | -3.7% | -1.4% | -6.2% |
| **Renumbered** | **-3.8%** | **-5.3%** | **-3.3%** | **-5.1%** | **-3.9%** | **-5.1%** |

- Renumbering turns the slowest order into the fastest. On uniform demand it changes only which links
  are used, so the links cause the slowdown.
- It beats max-weight on all five workloads in kernel time and in full prefill (ms, median of 16):

| | gov_report | hotpotqa | multi_news | qasper | mixed |
|---|---|---|---|---|---|
| Max-weight | 1085 | 976 | 937 | 425 | 328 |
| Renumbered | 1063 (-2.0%) | 956 (-2.0%) | 918 (-2.1%) | 413 (-2.9%) | 319 (-2.7%) |

- Analysis only: method `deliverance_unique_round_robin_renumbered`, with the numbering in
  `DELIVERANCE_GPU_ORDER`. The numbering fits this server and is not derived from the topology.

**Why the order matters**

- `[testbed]` Measured: 0->4 and 1->5 together get 27.7 GB/s each, against 55 alone. 0->2 and 1->3
  together keep 56 each. So a neighbour pair shares one link, for cross-socket traffic only.
- With even demand, that link carries 8 transfers and a GPU port only 7. The link is the bottleneck, so
  any time it sits idle is lost. Bunching the cross-socket circuits leaves it idle before and after.
- A fluid simulation with this link reproduces the 17 measured orders (correlation 0.85; 0.42 with GPU
  ports only). It then predicted 20 unseen circuit sets before they were timed: correlation 0.95.
  Predicted fastest four: 10.0 ms. Predicted slowest four: 11.2 ms. Max-weight: 10.5 ms.
- The simulation gets the ranking right, not the time: it predicts 6.6-8.4 ms. Uniform demand only.
- Data and scripts: `local/links-20261230`.

**Open questions**

- Does the link model also predict the best circuits for real, uneven demand?
- Why was `joint_cut` removed: no gain, or simplification? (Ask Vamsi.)
- Should links constrain the decomposition, the admission policy, or both? With 4 lanes, up to 4
  matchings are in flight at once, so a clean decomposition alone does not prevent collisions.
- Does a split pair (one pair across several rounds) pay off? It would break invariant 4.

**Related work** (searched 2026-12-30, notes in `local/research_notes`)

- **VarioPath** (Fei et al., arXiv 2609.34340, September 2026, preprint) already does link-aware
  decomposition of uneven all-to-all on PCIe servers, online, in microseconds per round. It also reroutes
  through NICs, and cuts Qwen3-30B-A3B prefill by 19-27% against NCCL. **So link-aware decomposition
  alone is not new.** Its model runs rounds one after another, and it replaces only the exchange.
- FAST (NSDI 2026) uses Birkhoff matchings online, without shared links inside a server.
- Amponsah and Addanki (HotOptics 2026) prefer max-weight over Birkhoff for MoE, with a barrier per
  matching, in simulation. They name matching order with compute overlap as an open problem.
- Faraj and Yuan (IPDPS 2005) build contention-free phases for even all-to-all on switch trees.
- NCCL uses the plain rotation inside a node, the slowest order here. Its rounds overlap too.
- Not found: work that changes only the order of fixed circuits, or that schedules link-aware circuits
  while rounds overlap each other and the compute. This is a search result, not proof.

### 6. Copy rate

Checked on 2026-12-30. `[testbed]` The copy loop is not the limit. GB/s sent per GPU, with the loop
running alone:

| Traffic | Driver copy | Our loop |
|---|---|---|
| One GPU to one, same socket | 56 | 51 |
| All GPUs, one receiver each, same socket | 55 | 50 |
| All GPUs, four receivers each (first 4 renumbered circuits) | 30 | 40 |

- The kernel sends about 32 GB/s with four transfers in flight, so about 80% of what this pattern allows.
- More loads in flight do not help. More stripes help in some patterns, but not in the last one.
- Receivers reading instead of senders writing is much slower (22 against 40).
- Not explained: one flow across sockets gives 46, 51 or 55 GB/s, depending on how memory is set up.
- Data: `local/copy-loop-20261230`.

### 7. Better GEMM tiles

Parked, because compute is hidden behind communication on this setup. Compute alone takes 2-5 ms in
the six layers above.

- 64-row tiles are 84-96% full. Merging rows from all sources would give 98-99%, but tiles would
  wait for more arrivals.
- 32-row and 64-row tiles differ by only 2-3% at the best transfer settings.

**Revisit if** the interconnect is much faster, the experts are larger, or ideas 1-6 make compute
the limit.

### 8. Barrier between circuits

**Explore later.** All ranks finish a circuit before any rank starts the next, first for dispatch, then
for combine. This breaks invariant 1, so it is an experiment and not a plan.

Tested on 2026-12-30 with one transfer at a time, then removed from the kernel:

- **Synthetic, strongly skewed demand:** max-weight beats round-robin by 22-30% in kernel time. Without
  the barrier the two tie.
- **Uniform demand:** the barrier makes both faster (8-13%), probably because two ranks no longer send
  to the same receiver.
- **Real workloads:** no clear winner. Full prefill in ms, without -> with the barrier:

| Workload | Max-weight | Round-robin | Renumbered |
|---|---|---|---|
| gov_report | 1298 -> 1331 | 1296 -> 1322 | 1266 -> 1343 |
| hotpotqa | 1206 -> 1221 | 1203 -> 1235 | 1157 -> 1226 |
| multi_news | 1122 -> 1169 | 1127 -> 1178 | 1097 -> 1161 |
| qasper | 535 -> 529 | 537 -> 528 | 521 -> 526 |
| mixed | 398 -> 398 | 387 -> 376 | 374 -> 381 |

- One transfer at a time is 17-27% slower than four, so all of these are slower than the normal kernel.
- With the barrier, renumbered loses its lead on LongBench: circuits no longer overlap, so their order
  stops mattering.
- To bring it back: `git apply local/one-transfer-20261230/barrier.patch` (written against `46a2d7cc3`),
  then set `DELIVERANCE_BARRIER=1`. Results are in the same folder.

**Worth exploring:** more skewed models or workloads, and a barrier with several transfers in flight.

## TODO

**First: send a token once per GPU**

- [x] Measure the duplicate (token, GPU) rate on real routing
- [x] Packing and lists, with exact correctness tests (`backend/unique.py`)
- [x] Exchange per-segment counts and plan from `U` and `C`
- [x] Kernel option: indexed row reads, and summing during the return
- [x] Check outputs against today's kernel
- [x] Time 12 layers per workload, then full prefill
- [x] Cut the extra preparation per layer (1.1 ms to 0.21 ms)
- [x] Calibrate transfer settings for the new version (no real gain)
- [x] Report the real traffic
- [ ] Add the once-per-GPU methods to the default comparison and report
- [ ] Backward pass
- [x] Give stock and TBO the same change
- [x] Explain why TBO nearly catches up on the longest workloads (it also overlaps attention)

**Second: evaluation**

- [x] Compare max-weight matching with a round-robin decomposition inside the megakernel
- [x] Find out how skewed demand must be before max-weight wins (it does not, up to 3.9x)
- [x] Compare circuits built around the min cut (`min_cut`, `min_cut_overlap`)
- [ ] Explain the rest of the gap between circuit choices. First check: transfers arriving per receiver
- [ ] Decide what the paper claims. Demand-aware pairs do not help here, but the circuit order does
- [ ] Calibrate on one batch and measure on another. Today both use the same batch

**Shelved: weighted admission**

- [x] Record segment timestamps (as a patch, see the traces in idea 2)
- [x] Decide whether weighted admission is still worth building (shelved, 2026-12-31)

**Maybe later**

- [x] Literature check for link-aware decomposition (VarioPath is very close)
- [ ] Try more than 4 segments per matching
- [ ] Barrier between circuits (idea 8)

## Decision log

| Date | Decision |
|---|---|
| 2026-12-28 | The megakernel replaces the stream-based dispatcher as the main line |
| 2026-12-29 | Scheduling comes before GEMM tiling, because communication is the limit |
| 2026-12-29 | Dispatch gets a priority bonus over combine; `w` = 1.15 is a starting guess to be swept |
| 2026-12-29 | Link-aware decomposition is a possible research direction of its own, separate from weighted admission |
| 2026-12-29 | Order of work: weighted admission, then max-weight vs round-robin, then sending a token once per GPU |
| 2026-12-29 | New order: sending a token once per GPU moves to first, because the measured gain is far larger. Weighted admission moves to later |
| 2026-12-30 | Link-aware scheduling is a separate project for later. For now we only use published results that improve the current megakernel |
| 2026-12-31 | Weighted admission is shelved. The idea stays here for reference and its design draft is removed |
| 2026-12-31 | The barrier is removed from the kernel and kept as an idea to explore later |

## Usage

From `<MEGATRON_ROOT>`. The prefill runs need exclusive access to the GPUs.

```bash
source .venv/bin/activate
python -m pytest -q deliverance/tests                                 # CPU tests
python -m torch.distributed.run --nproc-per-node 8 -m pytest -q \
  deliverance/tests/test_unique.py -k "kernel or alltoall"            # once-per-GPU kernel and baseline, 8 GPUs
python -m deliverance.exclusive python -m torch.distributed.run --nproc-per-node 8 \
  --module deliverance.skew --out local/skew.csv                      # demand skew sweep, 8 GPUs
MODES="longbench_qasper" bash deliverance/scripts/run_inference.sh    # one workload
bash deliverance/scripts/run_inference.sh                             # all workloads
```
