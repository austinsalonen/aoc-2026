# Advent of Code 2026

Two solutions per day, side by side:

- `dayNN/dayNN.py`: a plain Python reference solution, written by hand.
- `dayNN/libdayNN.so`: a sub-millisecond x86-64 assembly (or C + assembly)
  solution. **These were written by Claude** (Anthropic's model, via Claude Code),
  with the goal of solving every day's both parts in well under a millisecond
  on the machine below. The Python solutions serve as the correctness oracle.

Puzzle inputs (`dayNN/dayNN.in`) are not committed, per Advent of Code's request.
The public example grids for day 3 (`day03/test*.in`) are.

## Walkthrough site

`docs/` is a static site that explains each assembly solution with step-by-step
SVG animations (parse pipelines, the day 1 min/max network, the day 3 bitmap
kernel). Open `docs/index.html` in a browser, or serve it with
`python3 -m http.server -d docs`. It is laid out for GitHub Pages (`docs/`
folder on `master`). The animations use synthetic data and the public example
grids, never the puzzle inputs.

## Layout

```
aoc.h            contract between the harness and each day's shared object
harness.c        loads dayNN/libdayNN.so, checks answers, times dayNN_solve
harness.py       the same for dayNN/dayNN.py (load/solve functions)
Makefile         `make` builds every day + harness, `make run`, `make run-py`
dayNN/SOLUTION   manifest: day, input, shared, python, answer1, answer2
dayNN/Makefile   builds that day's libdayNN.so (and any standalone drivers)
```

Each shared object exports `dayNN_load` (file I/O and allocation, untimed),
`dayNN_solve` (both parts in one pass, timed) and `dayNN_free`. The Python
modules export `load(path)` and `solve(handle)` with the same split.

```sh
make run              # assembly: all days, best of 201 runs
./harness -n 20 3     # one day, fewer repeats
make run-py           # Python: all days, best of 6 runs
./harness.py -n 1 3   # one day, single repeat (day 3 takes ~4 s in Python)
```

Both harnesses pin themselves to the core with the highest advertised max
frequency, print both answers with an ok/WRONG check against the manifest, and
report the cold (first-call) and best repeated solve time.

## Target hardware

The assembly is not portable; it is written for the machine it is benchmarked
on and uses whatever that machine offers.

| | |
|---|---|
| CPU | AMD Ryzen 7 255 (Zen 4, "Hawk Point"), 8 cores / 16 threads |
| Clock | up to 5.0 GHz on every core (no hybrid core mix) |
| SIMD | AVX2, and AVX-512 F/CD/BW/DQ/VL/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/IFMA/BF16, GFNI, VAES, VPCLMULQDQ |
| Scalar bit ops | BMI1, BMI2 (`shlx`, `pext`, `pdep`, all fast on Zen 4), POPCNT, LZCNT/TZCNT, ADX |
| Cache | 32 KiB L1d and 1 MiB L2 per core, 16 MiB L3 |
| OS / toolchain | Linux 7.2 (Omarchy), GCC 16.2, GNU as |

The solutions were first written for an Intel Core Ultra X7 358H (Panther Lake,
AVX2 only) and then reworked for this machine; each day's page in `docs/` says
what changed and what did not pay off.

Why this shapes the code:

- **AVX-512 is available, but executes as two 256-bit halves on Zen 4**, so
  `zmm` rarely doubles throughput. What pays is the new instructions at any
  width: mask registers, `vpermb` (a full 32/64-byte permute in one instruction),
  `vpternlogd`, `vpcompressd` into a register, `vpmullq`, `vpopcnt*`.
  Gathers are slow and stall behind recent scalar stores to the same lines;
  scatters and `vpcompress` straight to memory are slower still.
- **BMI2 and POPCNT** replace the scalar tails: variable shifts without `cl`,
  `tzcnt` to walk set bits, `sbb`/`adc` counters, hardware `popcnt`.
- **The harnesses pin to one core** (the one with the highest
  `cpuinfo_max_freq`; on this chip they are all equal, so cpu 0). Pinning still
  matters: migrations between cores cost more than most of the solves.
- **The inputs are small enough to live in L1/L2** (a few KiB to ~100 KiB), so
  the kernels are instruction-bound, not memory-bound: with the benchmark's
  branches learned they run above 3 instructions per cycle, and the time is
  roughly the instruction count. That is what makes hand scheduling the
  instruction stream worthwhile at all.
- Day 1 also assumes its input's fixed line width (`ddd\n`) to parse 16 IDs per
  iteration; the loader provides the write slack the vector tail needs.

Requirements are also recorded per day in `dayNN/SOLUTION` (`requires = ...`).
Days that use AVX-512 need a CPU with the listed subsets (Zen 4 or later, or an
Intel part with AVX-512); the timings below are only meaningful on the hardware
above.

## Timings on this machine

Output of both harnesses on the AMD Ryzen 7 255, with the answer lines removed
(each was checked `ok` against the manifest). `load` (reading the file) is
excluded from the solve time. Three assembly runs in the same session gave
totals of 671.8, 667.1 and 673.9 us; this is the middle one.

`./harness -n 3001` (assembly):

```
pinned to cpu 0
day 01  solve (both parts): cold      1.3 us   best of 3002:      0.7 us
day 01  load (file + alloc, not counted): 14.0 us
day 02  solve (both parts): cold      0.1 us   best of 3002:      0.0 us
day 02  load (file + alloc, not counted): 7.6 us
day 03  solve (both parts): cold     67.2 us   best of 3002:     30.9 us
day 03  load (file + alloc, not counted): 113.0 us
day 04  solve (both parts): cold     15.0 us   best of 3002:      3.3 us
day 04  load (file + alloc, not counted): 16.2 us
day 05  solve (both parts): cold     22.5 us   best of 3002:      9.3 us
day 05  load (file + alloc, not counted): 8.9 us
day 06  solve (both parts): cold      9.7 us   best of 3002:      8.5 us
day 06  load (file + alloc, not counted): 396.2 us
day 07  solve (both parts): cold     58.3 us   best of 3002:     15.5 us
day 07  load (file + alloc, not counted): 2054.2 us
day 08  solve (both parts): cold      0.4 us   best of 3002:      0.1 us
day 08  load (file + alloc, not counted): 9.2 us
day 09  solve (both parts): cold     69.1 us   best of 3002:     26.7 us
day 09  load (file + alloc, not counted): 2060.8 us
day 10  solve (both parts): cold   1550.5 us   best of 3002:    546.0 us
day 10  load (file + alloc, not counted): 48.5 us
day 11  solve (both parts): cold     12.8 us   best of 3002:      4.1 us
day 11  load (file + alloc, not counted): 8851.4 us
day 12  solve (both parts): cold     34.6 us   best of 3002:     21.9 us
day 12  load (file + alloc, not counted): 298.2 us

12 day(s): cold total 1841.6 us, best total 667.1 us -> sub-millisecond: YES
```

`./harness.py -n 6` (Python 3.14; days 6 and 7 need the `z3` module, which is
not installed here):

```
pinned to cpu 0
day 01  solve (both parts): cold      681.0 us   best of 7:      217.6 us
day 01  load (file I/O, not counted): 20.8 us
day 02  solve (both parts): cold      215.4 us   best of 7:      184.6 us
day 02  load (file I/O, not counted): 12.7 us
day 03  solve (both parts): cold  5169947.3 us   best of 7:  5169947.3 us
day 03  load (file I/O, not counted): 26.1 us
day 04  solve (both parts): cold     3202.3 us   best of 7:     3168.7 us
day 04  load (file I/O, not counted): 405.5 us
day 05  solve (both parts): cold    98378.4 us   best of 7:    97585.9 us
day 05  load (file I/O, not counted): 13.4 us
day06   cannot import day06/day06.py: ModuleNotFoundError("No module named 'z3'")
day07   cannot import day07/day07.py: ModuleNotFoundError("No module named 'z3'")
day 08  solve (both parts): cold       42.0 us   best of 7:       25.0 us
day 08  load (file I/O, not counted): 18.3 us
day 09  solve (both parts): cold   268864.9 us   best of 7:   264457.1 us
day 09  load (file I/O, not counted): 18.0 us
day 10  solve (both parts): cold  2778779.8 us   best of 7:  2778779.8 us
day 10  load (file I/O, not counted): 21.5 us
day 11  solve (both parts): cold   266591.7 us   best of 7:   266591.7 us
day 11  load (file I/O, not counted): 20.0 us
day 12  solve (both parts): cold   309994.0 us   best of 7:   309994.0 us
day 12  load (file I/O, not counted): 26.0 us

10 day(s): cold total 8896696.8 us, best total 8890951.6 us -> sub-millisecond: no
```

Build artifacts (`*.o`, `*.so`, `*.a`, binaries) are ignored; `make` recreates them.
