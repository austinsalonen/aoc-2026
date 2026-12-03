#!/usr/bin/env python3
"""harness.py -- runs every day's Python solution and times each part.

Python twin of harness.c.  Usage:
    ./harness.py [-n repeats] [-c cpu] [day ...]
  -n N   repeat the solve N times after the cold run and report the best (default 5)
  -c N   pin to CPU N (default: the CPU with the highest max frequency; -c -1 leaves
         the scheduler alone)
  day    e.g. "3" or "day03"; default: every dayNN/ with a SOLUTION manifest

Contract (the Python side of aoc.h).  Day NN lives in ./dayNN/ and provides:
    dayNN/SOLUTION       key = value manifest; keys used here:
                           day      = N
                           input    = dayNN.in        (relative to dayNN/)
                           python   = dayNN.py        (relative to dayNN/; default dayNN.py)
                           answer1  = ...   answer2 = ...   (optional, checked)
    dayNN/dayNN.py       a module exporting
        load(input_path) -> handle        file I/O; not timed
        solve(handle)    -> (part1, part2) timed: both parts, one pass

Per day it prints both answers, the cold (first-call) solve time and the best
repeated time.  As in timeit, the garbage collector is paused during a timed call.
"""
import gc
import importlib.util
import os
import re
import sys
import time
from argparse import ArgumentParser


def read_manifest(d):
    """Parse dayNN/SOLUTION; returns a dict or None if it is missing or incomplete."""
    try:
        with open(os.path.join(d, 'SOLUTION')) as f:
            lines = f.readlines()
    except OSError:
        return None
    m = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, val = line.partition('=')
        m[key.strip()] = val.strip()
    if 'day' not in m or 'input' not in m:
        return None
    m['day'] = int(m['day'])
    m.setdefault('python', f'day{m["day"]:02d}.py')
    for k in ('answer1', 'answer2'):
        if k in m:
            m[k] = int(m[k])
    return m


def import_solution(path, day):
    spec = importlib.util.spec_from_file_location(f'aoc_day{day:02d}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timed(fn, *args):
    """Call fn(*args) with GC paused; returns (result, elapsed microseconds)."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter_ns()
        r = fn(*args)
        dt = time.perf_counter_ns() - t0
    finally:
        if was_enabled:
            gc.enable()
    return r, dt / 1e3


def check(m, key, got):
    if key not in m:
        return ''
    return 'ok' if m[key] == got else 'WRONG'


def run_day(d, repeats, tot):
    m = read_manifest(d)
    if m is None:
        print(f'{d:<6}  no SOLUTION manifest, skipped')
        return 1
    day = m['day']
    py = os.path.join(d, m['python'])
    inp = os.path.join(d, m['input'])
    if not os.path.exists(py):
        print(f'{d:<6}  no Python solution {py}, skipped')
        return 1
    try:
        mod = import_solution(py, day)
    except Exception as e:  # noqa: BLE001 -- report and move on to the next day
        print(f'{d:<6}  cannot import {py}: {e!r}')
        return 1
    load, solve = getattr(mod, 'load', None), getattr(mod, 'solve', None)
    if not callable(load) or not callable(solve):
        print(f'{d:<6}  {py} lacks load(path) / solve(handle)')
        return 1

    t0 = time.perf_counter_ns()
    h = load(inp)
    tload = (time.perf_counter_ns() - t0) / 1e3

    (a1, a2), cold = timed(solve, h)
    best = cold
    for r in range(repeats):
        (b1, b2), dt = timed(solve, h)
        if (b1, b2) != (a1, a2):
            print(f'{d}: inconsistent answer on repeat {r}', file=sys.stderr)
        best = min(best, dt)

    print(f'day {day:02d}  part 1: {a1!s:<16} {check(m, "answer1", a1)}')
    print(f'day {day:02d}  part 2: {a2!s:<16} {check(m, "answer2", a2)}')
    print(f'day {day:02d}  solve (both parts): cold {cold:10.1f} us   best of {repeats + 1}: {best:10.1f} us')
    print(f'day {day:02d}  load (file I/O, not counted): {tload:.1f} us')
    tot['cold'] += cold
    tot['best'] += best
    tot['days'] += 1
    tot['wrong'] += sum(1 for k, a in (('answer1', a1), ('answer2', a2)) if k in m and m[k] != a)
    return 0


def fastest_cpu():
    """CPU with the highest cpuinfo_max_freq, or -1 if sysfs is unavailable."""
    best, bestf = -1, -1
    for c in range(1024):
        p = f'/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq'
        try:
            with open(p) as f:
                khz = int(f.read().strip() or 0)
        except OSError:
            break
        if khz > bestf:
            best, bestf = c, khz
    return best


def main(argv=None):
    ap = ArgumentParser(description='run and time the Python AoC solutions')
    ap.add_argument('-n', dest='repeats', type=int, default=5, metavar='REPEATS')
    ap.add_argument('-c', dest='cpu', type=int, default=None, metavar='CPU')
    ap.add_argument('days', nargs='*', metavar='day')
    args = ap.parse_args(argv)

    cpu = fastest_cpu() if args.cpu is None else args.cpu
    if cpu >= 0 and hasattr(os, 'sched_setaffinity'):
        try:
            os.sched_setaffinity(0, {cpu})
            print(f'pinned to cpu {cpu}')
        except OSError as e:
            print(f'sched_setaffinity: {e}', file=sys.stderr)

    if args.days:
        dirs = [a if a.startswith('day') else f'day{int(a):02d}' for a in args.days]
    else:
        dirs = sorted(e for e in os.listdir('.')
                      if re.fullmatch(r'day\d\d', e) and os.access(os.path.join(e, 'SOLUTION'), os.R_OK))
    if not dirs:
        print('no dayNN/SOLUTION manifests found')
        return 1

    tot = {'cold': 0.0, 'best': 0.0, 'days': 0, 'wrong': 0}
    for d in dirs:
        run_day(d, args.repeats, tot)
    print(f'\n{tot["days"]} day(s): cold total {tot["cold"]:.1f} us, best total {tot["best"]:.1f} us'
          f' -> sub-millisecond: {"YES" if tot["best"] < 1000.0 else "no"}'
          f'{"   (WRONG ANSWERS!)" if tot["wrong"] else ""}')
    return 1 if tot['wrong'] else 0


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.exit(main())
