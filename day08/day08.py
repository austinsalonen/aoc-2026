"""Day 8.  `python3 day08.py [input]` runs the example test then prints both answers;
../harness.py imports load/solve.  Reference implementation for cross-checking.

Both answers are strings.  For the harness's int64 each letter is encoded as its 0-based
position in the seed, as a decimal digit (seed hqrnpjkg, password "pq..." -> 41...).
"""
import math
import os
import sys
from math import isqrt

HERE = os.path.dirname(os.path.abspath(__file__))
PART2 = 10 ** 14


def extend(seed, upto):
    """The string extension algorithm as stated, until the string holds `upto` letters."""
    s, n = seed, 1
    while len(s) < upto:
        s += s[n - 1:n - 1 + n][::-1]
        n += 1
    return s


def position(k, p):
    """The seed position (0..k-1) holding the letter at 0-based position p of the
    extended string.  Letter p was appended on step N, where
    k + N(N-1)/2 <= p < k + N(N+1)/2, as a mirror of the window s[N-1 .. 2N-2]."""
    while p >= k:
        m = p - k
        n = (isqrt(8 * m + 1) + 1) // 2        # N(N-1)/2 <= m < N(N+1)/2
        p = (2 * n - 2) - (m - n * (n - 1) // 2)
    return p


def positions(seed, start, length):
    return [position(len(seed), start - 1 + i) for i in range(length)]


def parse(text):
    fields = [line.partition(':')[2].strip() for line in text.splitlines() if ':' in line]
    return fields[0], int(fields[1]), int(fields[2])


def load(path):
    with open(path) as f:
        return f.read()


def encode(idx):
    return int(''.join(str(i) for i in idx))


def solve_text(text):
    seed, start, length = parse(text)
    p1 = positions(seed, start, length)
    p2 = positions(seed, start + PART2, length)
    letters = lambda idx: ''.join(seed[i] for i in idx)
    return letters(p1), encode(p1), letters(p2), encode(p2)


def solve(text):
    _, a1, _, a2 = solve_text(text)
    return a1, a2


def test():
    # Example from https://adventofcode.com/2026/day/8
    seed = 'abcde'
    s = extend(seed, 67)
    assert s.startswith('abcdeacbedccaedebcaecdebcaaccdebcdeaccdebbedeaccdeacbedeaccdceacbedeacc')
    assert s[59:67] == 'dceacbed'
    assert ''.join(seed[p] for p in positions(seed, 60, 8)) == 'dceacbed'
    assert ''.join(seed[p] for p in positions(seed, PART2 + 60, 8)) == 'edebcaac'
    # the closed form agrees with the literal extension for every position below 5000
    assert all(seed[position(5, p)] == s[p] for p in range(len(s)))
    s = extend('hqrnpjkg', 5000)
    assert all('hqrnpjkg'[position(8, p)] == s[p] for p in range(5000))
    # day08.S computes N as floor((1 + sqrt(8m+1)) / 2) in double precision; check the
    # floor is exact where it matters (see the argument in day08.S)
    for m in list(range(200000)) + [PART2 + 54 + i for i in range(64)] + [(1 << 50) - 1]:
        n = (isqrt(8 * m + 1) + 1) // 2
        assert math.floor((1.0 + math.sqrt(8.0 * m + 1.0)) * 0.5) == n, m


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day08.in')
    t1, a1, t2, a2 = solve_text(load(path))
    print(f'part 1 = {t1} ({a1})')
    print(f'part 2 = {t2} ({a2})')
