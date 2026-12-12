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
| CPU | Intel Core Ultra X7 358H (Panther Lake), 16 cores, no SMT |
| Core mix | hybrid: 4.8 GHz / 4.7 GHz P-cores, 3.7 GHz and 3.3 GHz E-cores |
| SIMD | AVX2 and AVX-VNNI (256-bit); **no AVX-512** |
| Scalar bit ops | BMI1, BMI2 (`shlx`, `pext`, `pdep`), POPCNT, LZCNT/TZCNT |
| Cache | 48 KiB L1d per P-core, 24 MiB L2 total, 18 MiB L3 |
| OS / toolchain | Linux 7.2 (Omarchy), GCC 16.2, GNU as |

Why this shapes the code:

- **AVX2 is the widest vector ISA available**, so every hot loop is built on
  256-bit `ymm` registers: `vpmaddubsw`/`vpmaddwd` digit parsing (day 1),
  `vpshufb` nibble classification and `vpmovmskb` (day 2), and the
  load/AND/`vptest` bitmap kernels of day 3. AVX-512 masks, `vpcompress` or
  512-bit popcount would have changed the designs, but the chip lacks them.
- **BMI2 and POPCNT** replace the scalar tails: variable shifts without `cl`,
  `tzcnt` to walk set bits, and hardware `popcnt` on the rare hit path of day 3.
- **The hybrid core layout** is why the harnesses pin to the fastest P-core
  by reading `cpuinfo_max_freq`. On an E-core the same code is noticeably slower
  and timings jitter as the scheduler migrates the process.
- **The inputs are small enough to live in L1/L2** (a few KiB to ~100 KiB), so
  the kernels are instruction-bound, not memory-bound, which is what makes
  hand scheduling the instruction stream worthwhile at all.
- Day 1 also assumes its input's fixed line width (`ddd\n`) to parse 16 IDs per
  iteration; the loader provides the write slack the vector tail needs.

Requirements are also recorded per day in `dayNN/SOLUTION` (`requires = ...`).
The code runs on any x86-64 with AVX2, BMI1, BMI2 and POPCNT, but the timings
below are only meaningful on the hardware above.

## Timings on this machine

Output of both harnesses, with the answer lines removed (each was checked `ok`
against the manifest). `load` (reading the file) is excluded from the solve time.

`make run` (assembly, `./harness`):

```
pinned to cpu 1
day 01  solve (both parts): cold      1.0 us   best of 201:      0.7 us
day 01  load (file + alloc, not counted): 8.8 us
day 02  solve (both parts): cold      0.1 us   best of 201:      0.0 us
day 02  load (file + alloc, not counted): 4.7 us
day 03  solve (both parts): cold     96.1 us   best of 201:     57.5 us
day 03  load (file + alloc, not counted): 235.7 us
day 04  solve (both parts): cold     19.9 us   best of 201:     12.2 us
day 04  load (file + alloc, not counted): 18.2 us
day 05  solve (both parts): cold     63.5 us   best of 201:     35.2 us
day 05  load (file + alloc, not counted): 6.3 us
day 06  solve (both parts): cold     18.4 us   best of 201:     16.6 us
day 06  load (file + alloc, not counted): 280.8 us
day 07  solve (both parts): cold     99.0 us   best of 201:     49.4 us
day 07  load (file + alloc, not counted): 474.2 us
day 08  solve (both parts): cold      0.8 us   best of 201:      0.2 us
day 08  load (file + alloc, not counted): 6.8 us
day 09  solve (both parts): cold    120.6 us   best of 201:     59.3 us
day 09  load (file + alloc, not counted): 423.9 us
day 10  solve (both parts): cold    867.7 us   best of 201:    455.2 us
day 10  load (file + alloc, not counted): 47.5 us
day 11  solve (both parts): cold     24.4 us   best of 201:      8.2 us
day 11  load (file + alloc, not counted): 951.9 us
day 12  solve (both parts): cold    107.3 us   best of 201:     55.1 us
day 12  load (file + alloc, not counted): 78.2 us

12 day(s): cold total 1418.8 us, best total 749.9 us -> sub-millisecond: YES
```

`make run-py` (Python 3.14, `./harness.py`):

```
pinned to cpu 1
day 01  solve (both parts): cold     1584.5 us   best of 6:      553.6 us
day 01  load (file I/O, not counted): 59.4 us
day 02  solve (both parts): cold      545.3 us   best of 6:      462.4 us
day 02  load (file I/O, not counted): 43.7 us
day 03  solve (both parts): cold  5264980.5 us   best of 6:  5030981.4 us
day 03  load (file I/O, not counted): 99.5 us
day 04  solve (both parts): cold     3324.4 us   best of 6:     2975.0 us
day 04  load (file I/O, not counted): 400.9 us
day 05  solve (both parts): cold    87186.5 us   best of 6:    83337.8 us
day 05  load (file I/O, not counted): 41.1 us
day 06  solve (both parts): cold    23042.6 us   best of 6:     6560.5 us
day 06  load (file I/O, not counted): 26.0 us
day 07  solve (both parts): cold   135891.8 us   best of 6:   126617.3 us
day 07  load (file I/O, not counted): 26.8 us
day 08  solve (both parts): cold       50.5 us   best of 6:       26.7 us
day 08  load (file I/O, not counted): 19.7 us
day 09  solve (both parts): cold   251410.3 us   best of 6:   251410.3 us
day 09  load (file I/O, not counted): 30.7 us
day 10  solve (both parts): cold  2603419.4 us   best of 6:  2516999.3 us
day 10  load (file I/O, not counted): 22.4 us
day 11  solve (both parts): cold   230523.5 us   best of 6:   228183.6 us
day 11  load (file I/O, not counted): 18.7 us
day 12  solve (both parts): cold   287803.3 us   best of 6:   287610.6 us
day 12  load (file I/O, not counted): 29.0 us

12 day(s): cold total 8889762.6 us, best total 8535718.7 us -> sub-millisecond: no
```

Build artifacts (`*.o`, `*.so`, `*.a`, binaries) are ignored; `make` recreates them.
