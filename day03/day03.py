"""Day 3.  `python3 day03.py [input]` runs the example tests then prints both answers;
../harness.py imports load/solve.  Reference (slow) implementation for cross-checking."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read_grid(lines):
    corners = set()

    for i, line in enumerate(lines):
        for j, c in enumerate(line.strip()):
            if c == '#':
                corners.add((i, j))
    return sorted(list(corners))


def squares(corners):
    count = 0

    for c in corners:
        x, y = c
        for c1 in [c1 for c1 in corners if c1[0] == x and c1[1] > y]:
            _, y1 = c1
            dy = y1 - y

            if (x + dy, y) in corners and (x + dy, y + dy) in corners:
                count += 1

    return count


def rotated_squares(corners):
    count = 0

    for c in corners:
        x, y = c
        for c1 in [c1 for c1 in corners if c1[0] >= x and c1[1] > y]:
            x1, y1 = c1
            dx = x1 - x
            dy = y1 - y

            if (x + dy, y - dx) in corners and (x1 + dy, y1 - dx) in corners:
                count += 1

    return count


def load(path):
    with open(path) as f:
        return f.readlines()


def solve(lines):
    g = read_grid(lines)
    return squares(g), rotated_squares(g)


def part1(file):
    return squares(read_grid(load(os.path.join(HERE, file))))


def part2(file):
    return rotated_squares(read_grid(load(os.path.join(HERE, file))))


def test():
    # Examples from https://adventofcode.com/2026/day/3
    # test01-04: one square each; test05-08: two squares each;
    # test09: 5 squares (four small, one large); test10: 30 squares
    assert part1('test01.in') == 1
    assert part1('test02.in') == 1
    assert part1('test03.in') == 1
    assert part1('test04.in') == 1
    assert part1('test05.in') == 2
    assert part1('test06.in') == 2
    assert part1('test07.in') == 2
    assert part1('test08.in') == 2
    assert part1('test09.in') == 5
    assert part1('test10.in') == 30


def test2():
    # Examples from https://adventofcode.com/2026/day/3#part2 (rotated squares allowed)
    # test01, test11-13: one square each (test11-13 are rotated)
    # test14-15: 6 squares each (four small, one medium, one large)
    # test04: 5 squares (was 1 in part 1); test16: 196 squares (7x7 full grid)
    assert part2('test01.in') == 1
    assert part2('test11.in') == 1
    assert part2('test12.in') == 1
    assert part2('test13.in') == 1
    assert part2('test14.in') == 6
    assert part2('test15.in') == 6
    assert part2('test04.in') == 5
    assert part2('test16.in') == 196


if __name__ == '__main__':
    test()
    test2()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day03.in')
    p1, p2 = solve(load(path))
    print(f'part 1: {p1}')
    print(f'part 2: {p2}')
