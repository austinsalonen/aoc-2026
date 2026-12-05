"""Day 4.  `python3 day04.py [input]` runs the example test then prints both answers;
../harness.py imports load/solve.  Reference (slow) implementation for cross-checking."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def fits(code, p):
    """True if repeating p instructions can print the barcode: positions i == j (mod p)
    get the same colour, so every residue class may hold at most one known colour."""
    for r in range(p):
        seen = '?'
        for c in code[r::p]:
            if c == '?':
                continue
            if seen == '?':
                seen = c
            elif seen != c:
                return False
    return True


def cost(code):
    """Fewest instructions for one barcode: its smallest consistent period (n always fits)."""
    n = len(code)
    for p in range(1, n):
        if fits(code, p):
            return p
    return n


def load(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def solve(codes):
    part1 = sum(cost(c) for c in codes)
    part2 = cost(''.join(codes))
    return part1, part2


def test():
    # Example from https://adventofcode.com/2026/day/4
    codes = load(os.path.join(HERE, 'test01.in'))
    assert [cost(c) for c in codes] == [3, 2, 5, 4, 1, 1]
    assert cost('') == 0
    assert cost('?') == 1
    assert cost('r?g') == 3          # '?' does not make compatibility transitive
    assert cost('r?r') == 1
    assert solve(codes)[0] == 16


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day04.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
