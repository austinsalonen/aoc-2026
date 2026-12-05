"""Day 5.  `python3 day05.py [input]` runs the example test then prints both answers;
../harness.py imports load/solve.  Reference (slow) implementation for cross-checking."""
import os
import sys
from itertools import permutations
from functools import reduce

HERE = os.path.dirname(os.path.abspath(__file__))


def replace(a, b):
    def replace(x):
        xs = []

        # 0 is the single digit "0": [0->8] turns it into 8, any other [A->B] leaves it alone
        if x == 0: return b if a == 0 else 0

        while x > 0:
            val = x % 10
            xs.append(b if val == a else val)
            x //= 10

        return reduce(lambda x, y: x * 10 + y, reversed(xs), 0)

    return replace


def append(n):
    def app(x):
        return x * 10 + n
    return app


def multiply(n):
    def mult(x):
        return x * n
    return mult


def divide(n):
    def div(x):
        return x // n
    return div


def octal(n):
    return int(f'{n:o}')


def bksp(n):
    return n // 10


def parse(text):
    btns = text.split()

    for btn in btns:
        if len(btn) == 3:
            yield append(int(btn[1]))

        if '*' in btn:
            yield multiply(int(btn[2:-1]))

        if '/' in btn:
            yield divide(int(btn[2:-1]))

        if '-' in btn:
            yield replace(int(btn[1]), int(btn[-2]))

        if btn == '[oct]':
            yield octal

        if btn == '[bksp]':
            yield bksp


def apply(btns):
    res = 0

    for btn in btns:
        res = btn(res)
    return res


def n_presses(btns, presses):
    """Every value reachable from 0 with at most `presses` button presses."""
    results = set()

    while presses > 0:
        results |= set(apply(ps) for ps in permutations(btns * presses, presses))
        presses -= 1

    return results


def lt_10k(btns):
    """Every value reachable from 0 with any number of presses; a press that would
    show more than four digits does nothing."""
    results = set([0])
    repeat = True

    while repeat:
        repeat = False
        ns = list(results)

        for n in ns:
            for btn in btns:
                res = btn(n)
                if res > 9999: continue
                repeat |= (res not in results)
                results.add(res)

    return results


def load(path):
    with open(path) as f:
        return f.read()


def solve(text):
    btns = list(parse(text))
    return sum(n_presses(btns, 3)), sum(lt_10k(btns))


def test():
    # Example from https://adventofcode.com/2026/day/5
    btns = list(parse(load(os.path.join(HERE, 'test01.in'))))
    assert btns[0](0) == 9 and btns[0](9) == 99
    assert btns[1](123) == 1107 and btns[1](0) == 0
    assert btns[2](118) == 59
    assert btns[3](101) == 909 and btns[3](0) == 0
    assert replace(0, 8)(0) == 8 and replace(1, 8)(101) == 808
    assert octal(123) == 173 and octal(173) == 255
    assert bksp(26) == 2 and bksp(2) == 0 and bksp(0) == 0
    assert sum(n_presses(btns, 3)) == 4268
    assert sum(lt_10k(btns)) == 35332647


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day05.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
