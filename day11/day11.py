"""AoC 2026 day 11 "Warehouse Logistics": the Python reference solution.

Each line is  acc = acc + X  or  acc = X - acc, optionally followed by
if acc < Y  or  if acc > Y.  Part 1 runs the program on 2026; part 2 counts the
starting values that end at 2026.

Exports load(path) -> text and solve(text) -> (part1, part2) for ../harness.py.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
START = 2026

LINE = re.compile(r'acc = (?:acc \+ (-?\d+)|(-?\d+) - acc)(?: if acc ([<>]) (-?\d+))?$')


def parse(text):
    for line in text.splitlines():
        line = line.strip()
        if not line: continue
        m = LINE.fullmatch(line)
        if not m: raise ValueError(f'bad instruction: {line!r}')
        add, sub, op, y = m.groups()
        cond = (op, int(y)) if op else None
        if add is not None:
            yield ('add', int(add), cond)
        else:
            yield ('sub', int(sub), cond)


def step(acc, kind, x, cond):
    if cond:
        op, y = cond
        if op == '<' and not acc < y: return acc
        if op == '>' and not acc > y: return acc
    return acc + x if kind == 'add' else x - acc


def run(text, acc=START):
    for kind, x, cond in parse(text):
        acc = step(acc, kind, x, cond)
    return acc


def part1(text):
    return run(text, START)


# Part 2: run the program backwards.  Start with the set of final values {2026}
# and, for each instruction from last to first, compute the set of values the
# accumulator could have held before it.  Sets are kept as sorted, disjoint,
# inclusive integer intervals.  Each instruction is a translation or a
# reflection, so an interval maps to an interval; a condition just restricts
# which side of Y each branch applies to.
INF = 1 << 100

def inverse(kind, x, lo, hi):
    """Preimage of [lo, hi] under acc -> acc + x  or  acc -> x - acc."""
    return (lo - x, hi - x) if kind == 'add' else (x - hi, x - lo)

def clip(lo, hi, a, b):
    lo, hi = max(lo, a), min(hi, b)
    return (lo, hi) if lo <= hi else None

def merge(ivs):
    out = []
    for lo, hi in sorted(ivs):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out

def backward(text, target=START):
    s = [(target, target)]
    for kind, x, cond in reversed(list(parse(text))):
        nxt = []
        for lo, hi in s:
            if cond is None:
                nxt.append(inverse(kind, x, lo, hi))
                continue
            op, y = cond
            # where the condition holds, the instruction ran: take the preimage
            # where it fails, the value passed through unchanged
            if op == '<': ran, skipped = (-INF, y - 1), (y, INF)
            else:         ran, skipped = (y + 1, INF), (-INF, y)
            r = clip(*inverse(kind, x, lo, hi), *ran)
            k = clip(lo, hi, *skipped)
            if r: nxt.append(r)
            if k: nxt.append(k)
        s = merge(nxt)
    return s

def starts_for(text, target=START):
    return [v for lo, hi in backward(text, target) for v in range(lo, hi + 1)]

def part2(text):
    return sum(hi - lo + 1 for lo, hi in backward(text))


def load(path):
    with open(path) as f:
        return f.read()


def solve(text):
    return part1(text), part2(text)


def test():
    ex = load(os.path.join(HERE, 'day11.test'))
    assert 3545 == part1(ex)
    starts = starts_for(ex)
    assert starts[:5] == [412, 415, 416, 421, 422] and starts[-1] == 507 and len(starts) == 40, starts
    assert all(run(ex, s) == START for s in starts)


if __name__ == '__main__':
    test()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day11.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
