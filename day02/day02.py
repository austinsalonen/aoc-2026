"""Day 2.  `python3 day02.py [input]` prints both answers; ../harness.py imports load/solve."""
import os
import sys


def moves(prog):
    wps = {c: i for i, c in enumerate('roygbv')}

    pos = 'r'

    dist = 0
    for c in prog:
        delta = (wps[c] - wps[pos] if wps[c] > wps[pos] else 6 + wps[c] - wps[pos])
        dist += delta
        pos = c

    return dist


def load(path):
    with open(path) as f:
        return f.read().strip()


def solve(prog):
    part1 = moves(prog)
    part2 = moves(sorted(prog, key=lambda c: 'rvbgyo'.index(c)))
    return part1, part2


if __name__ == '__main__':
    assert moves('obbvb') == 16

    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'day02.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
