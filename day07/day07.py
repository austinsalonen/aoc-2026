"""day07.py -- AoC 2026 day 7 "Lava Flows": Python reference solution.

Each line places a named point: "A is at x,y", "B is dx,dy from A" or
"C is between A and B" (the midpoint).  Part 1 asks where SHOVEL is, part 2 where X
is.  Both answers are coordinate pairs, reported here as x * 100000 + y.

Part 1 follows SHOVEL's definitions forward with a memoised recursion; only the
names it depends on are ever resolved, which sidesteps the many lines that refer to
names never placed at all.  X cannot be reached that way: its chain ends in names
that are never placed directly.  But every line is a pair of linear equations in the
points' coordinates, and the whole set determines X even though forward evaluation
does not, so part 2 hands all of them to z3 and checks the answer is unique.
"""
import os
import sys

from z3 import Real, Solver, Or, sat, unsat

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(text):
    """Map each name to its rule: ('at', (x, y)), ('from', (dx, dy), src)
    or ('between', a, b).  Names defined more than once keep the last rule;
    in the real input every repeated name is off the SHOVEL's chain and all
    its definitions agree anyway."""
    rules = {}
    for line in text.splitlines():
        ps = line.split()
        if not ps:
            continue
        if 'at' in ps:
            rules[ps[0]] = ('at', tuple(int(n) for n in ps[-1].split(',')))
        elif 'from' in ps:
            rules[ps[0]] = ('from', tuple(int(n) for n in ps[2].split(',')), ps[-1])
        elif 'between' in ps:
            rules[ps[0]] = ('between', ps[-3], ps[-1])
    return rules


def shovel(text, target='SHOVEL'):
    rules = parse(text)
    memo = {}

    def pos(name):
        if name not in memo:
            match rules[name]:
                case ('at', p):
                    memo[name] = p
                case ('from', (dx, dy), src):
                    x, y = pos(src)
                    memo[name] = (x + dx, y + dy)
                case ('between', a, b):
                    (x1, y1), (x2, y2) = pos(a), pos(b)
                    assert (x1 + x2) % 2 == 0 and (y1 + y2) % 2 == 0, name
                    memo[name] = ((x1 + x2) // 2, (y1 + y2) // 2)
        return memo[name]

    return pos(target)


def where_is(text, target):
    """Coordinates of `target` from the whole instruction set as a linear system.

    Reals, not Ints: some decoy midpoints have odd coordinate sums and make the
    integer system unsatisfiable, while the answer for X is still an integer."""
    lines = [line.split() for line in text.splitlines() if line.strip()]
    names = {w for ps in lines for w in ps if w.isupper() and w.isalpha()}
    V = {n: (Real(n + '_x'), Real(n + '_y')) for n in names}

    s = Solver()
    for ps in lines:
        n = ps[0]
        if 'at' in ps:
            x, y = (int(v) for v in ps[-1].split(','))
            s.add(V[n][0] == x, V[n][1] == y)
        elif 'from' in ps:
            dx, dy = (int(v) for v in ps[2].split(','))
            a = V[ps[-1]]
            s.add(V[n][0] == a[0] + dx, V[n][1] == a[1] + dy)
        elif 'between' in ps:
            a, b = V[ps[-3]], V[ps[-1]]
            s.add(2 * V[n][0] == a[0] + b[0], 2 * V[n][1] == a[1] + b[1])

    assert s.check() == sat
    m = s.model()
    x, y = m[V[target][0]].as_long(), m[V[target][1]].as_long()

    s.add(Or(V[target][0] != x, V[target][1] != y))
    assert s.check() == unsat, f'{target} is not uniquely determined'
    return x, y


def load(path):
    with open(path) as f:
        return f.read()


def solve(text):
    (x1, y1) = shovel(text)
    (x2, y2) = where_is(text, 'X')
    return x1 * 100000 + y1, x2 * 100000 + y2


def test():
    # Example from https://adventofcode.com/2026/day/7
    text = load(os.path.join(HERE, 'day07.test'))
    assert shovel(text) == (10185, 13797)
    assert where_is(text, 'SHOVEL') == (10185, 13797)


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day07.in')
    text = load(path)
    print(f'part 1 = {shovel(text)}')
    print(f'part 2 = {where_is(text, "X")}')
