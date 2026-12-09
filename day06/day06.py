"""day06.py -- AoC 2026 day 6 "Obscured Airfield": Python reference solution.

Each line "ID-ID,ID,..." wires one light to some others.  The lights form an
n x n grid (n odd) whose IDs say nothing about where a light is.  Part 1 asks
for the ID of the light in the middle.  Part 2 gives the drawing's coordinates of
lights 1, 2 and 3 and asks where light 2026 is; the answer is a coordinate pair,
reported here as x * 100 + y.

The grid is recovered with breadth-first distances.  A corner (two wires) is the
origin; a second corner at distance n - 1 fixes an axis, and the two distances give
every light its grid index (i, j).  The centre is the light with the same distance
to all four corners.  The drawing is that grid under a rigid motion, an offset
plus one of the 8 symmetries of the square; z3 is asked for the one that puts
lights 1, 2 and 3 where they are given, and the query's position follows.  (Pure
Manhattan trilateration is not enough: three L1 "circles" can meet in two
points, which happens on the real input.)
"""
import os
import sys
from collections import defaultdict, deque

from z3 import And, Ints, Or, Solver, sat

HERE = os.path.dirname(os.path.abspath(__file__))

QUERY = '2026'
ANCHORS = {'1': (47, 30), '2': (29, 59), '3': (56, 35)}

# [[a, b], [c, d]] for each of the 8 signed permutation matrices
SYMMETRIES = [(1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1),
              (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0)]


def parse(text):
    graph = defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        a, _, rest = line.partition('-')
        for b in filter(None, rest.split(',')):
            graph[a].append(b)
            graph[b].append(a)
    return graph


def distances(graph, start):
    dist = {start: 0}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for w in graph[v]:
            if w not in dist:
                dist[w] = dist[v] + 1
                queue.append(w)
    return dist


class Grid:
    def __init__(self, graph):
        self.graph = graph
        self.n = n = round(len(graph) ** 0.5)
        assert n * n == len(graph) and n % 2 == 1, 'not an odd square grid'

        corners = [v for v, e in graph.items() if len(e) == 2]
        assert len(corners) == 4, corners
        c0 = corners[0]
        d0 = distances(graph, c0)
        c1 = next(c for c in corners[1:] if d0[c] == n - 1)   # an adjacent corner
        d1 = distances(graph, c1)
        self.corner_dist = [d0, d1] + [distances(graph, c) for c in corners[1:] if c != c1]

        # (i, j) with c0 = (0, 0) and c1 = (n - 1, 0): i + j = d0, (n - 1 - i) + j = d1
        self.index = {}
        for v in graph:
            i = (d0[v] - d1[v] + n - 1) // 2
            self.index[v] = (i, d0[v] - i)

    def centre(self):
        return next(v for v in self.graph
                    if len({d[v] for d in self.corner_dist}) == 1)

    def where_is(self, query, anchors):
        """Coordinates of `query` in the drawing, given those of the anchors."""
        ox, oy, a, b, c, d = Ints('ox oy a b c d')
        s = Solver()
        s.add(Or([And(a == ra, b == rb, c == rc, d == rd) for ra, rb, rc, rd in SYMMETRIES]))

        def place(v):
            i, j = self.index[v]
            return ox + a * i + b * j, oy + c * i + d * j

        for v, (px, py) in anchors.items():
            x, y = place(v)
            s.add(x == px, y == py)
        if s.check() != sat:
            raise ValueError(f'no rigid placement of the grid fits the anchors {anchors}')
        m = s.model()
        qx, qy = place(query)
        pos = (m.eval(qx).as_long(), m.eval(qy).as_long())

        # The anchors should pin the placement; refuse to guess otherwise.
        s.add(Or(qx != pos[0], qy != pos[1]))
        if s.check() == sat:
            m2 = s.model()
            raise ValueError(f'{query!r} is ambiguous: {pos} or '
                             f'{(m2.eval(qx).as_long(), m2.eval(qy).as_long())}')
        return pos


def load(path):
    with open(path) as f:
        return f.read()


def solve(text, query=QUERY, anchors=ANCHORS):
    g = Grid(parse(text))
    x, y = g.where_is(query, anchors)
    return int(g.centre()), x * 100 + y


def test():
    # Example from https://adventofcode.com/2026/day/6
    text = load(os.path.join(HERE, 'day06.test'))
    g = Grid(parse(text))
    assert g.centre() == '6'
    assert g.where_is('7', {'1': (11, 20), '2': (10, 22), '3': (12, 20)}) == (12, 22)


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day06.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2 // 100},{p2 % 100}')
