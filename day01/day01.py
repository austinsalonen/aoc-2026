"""Day 1.  `python3 day01.py [input]` prints both answers; ../harness.py imports load/solve."""
from collections import Counter
from functools import reduce
import os
import sys


def load(path):
    with open(path) as f:
        return f.read()


def product(ns):
    return reduce(lambda x, y: x * y[0], ns, 1)


def least_common(ids, n):
    return sorted(ids.items(), key=lambda x: x[1])[:n]


def solve(text):
    ids = Counter(int(n) for n in text.split())
    return product(ids.most_common(3)), product(least_common(ids, 3))


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'day01.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
