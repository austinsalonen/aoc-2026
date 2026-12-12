"""AoC 2026 day 12 "Warped Workshop": the Python reference solution.

The input is a schematic of room types.  Each type has a recursive diagram (an
n x n grid of room names) and a mundane diagram (an n x n grid of walls and
floors with one door in the middle of each wall).  The workshop is room T
expanded recursively eight times and then deployed in mundane mode: a square of
19^10 cells on a side for the puzzle input.  Part 1 is the fewest steps from any
floor cell of the leftmost column to any floor cell of the rightmost column.

The grid is never built.  A block at any level is a graph on its boundary doors,
and a block of level k is the n x n arrangement of level k-1 blocks with facing
doors one step apart.  For every room type and level the distances between its
boundary doors are computed with Dijkstra over that arrangement, and a door that
cannot reach any other door of its block is dropped: a path that enters a block
there can only come back out the same way.  In both the example and the puzzle
input this leaves at most four live doors per block at every level (the one in
the middle of each side), so each level costs a few dozen Dijkstra runs over a
graph of at most 4 n^2 nodes.

The puzzle has a single question; part 2 is reported as 0.

Exports load(path) -> text and solve(text) -> (part1, part2) for ../harness.py.
"""
import heapq
import os
import re
import sys
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
EXPANSIONS = 8
ROOT = 'T'
TOP, BOT, LEF, RIG = 0, 1, 2, 3
INF = float('inf')

ROOM = re.compile(r'Room "(.)":\n\n((?:[^\n]+\n)+)\n((?:[^\n]+\n)+)')


def parse(text):
    """name -> (recursive grid as list of strings, mundane grid as list of strings)"""
    rooms = {}
    for m in ROOM.finditer(text + '\n'):
        name, rec, mun = m.group(1), m.group(2).split(), m.group(3).split()
        rooms[name] = (rec, mun)
    if not rooms: raise ValueError('no rooms')
    n = len(next(iter(rooms.values()))[1])
    for name, (rec, mun) in rooms.items():
        if len(rec) != n or len(mun) != n or any(len(r) != n for r in rec + mun):
            raise ValueError(f'room {name!r}: grids are not {n}x{n}')
    return rooms


def room_doors(mun):
    """Level 0: the four door cells of a mundane room and the walking distance
    between each pair, by breadth-first search inside the room."""
    n = len(mun); h = n // 2
    doors = {(TOP, 0): (0, h), (BOT, 0): (n - 1, h), (LEF, 0): (h, 0), (RIG, 0): (h, n - 1)}
    M = {}
    for p, (sr, sc) in doors.items():
        if mun[sr][sc] != '.': continue
        dist = {(sr, sc): 0}
        dq = deque([(sr, sc)])
        while dq:
            r, c = dq.popleft()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < n and 0 <= cc < n and mun[rr][cc] == '.' and (rr, cc) not in dist:
                    dist[(rr, cc)] = dist[(r, c)] + 1
                    dq.append((rr, cc))
        M[p] = {q: dist[pos] for q, pos in doors.items() if q != p and pos in dist}
    return prune(M)


def prune(M):
    """Drop the doors that reach no other door of the block."""
    return {p: row for p, row in M.items() if row}


def expand(rec, sub, width):
    """The door-to-door distances of a block whose recursive diagram is rec, from
    the distances `sub` of its sub-blocks (width doors per side each).

    Nodes are the doors of the n x n sub-blocks; a sub-block's own distances are
    edges, and the facing doors of two adjacent sub-blocks are one step apart.
    Dijkstra from each door on the outer boundary gives the new block's rows."""
    n = len(rec)
    ids, adj = {}, []
    def node(key):
        if key not in ids:
            ids[key] = len(adj)
            adj.append([])
        return ids[key]
    for r in range(n):
        for c in range(n):
            for p, row in sub[rec[r][c]].items():
                u = node((r, c) + p)
                for q, d in row.items():
                    adj[u].append((node((r, c) + q), d))
    for (r, c, s, i), u in list(ids.items()):
        if s == RIG and (r, c + 1, LEF, i) in ids:
            v = ids[(r, c + 1, LEF, i)]
            adj[u].append((v, 1)); adj[v].append((u, 1))
        if s == BOT and (r + 1, c, TOP, i) in ids:
            v = ids[(r + 1, c, TOP, i)]
            adj[u].append((v, 1)); adj[v].append((u, 1))
    boundary = {}
    for (r, c, s, i), u in ids.items():
        if s == TOP and r == 0: boundary[u] = (TOP, c * width + i)
        if s == BOT and r == n - 1: boundary[u] = (BOT, c * width + i)
        if s == LEF and c == 0: boundary[u] = (LEF, r * width + i)
        if s == RIG and c == n - 1: boundary[u] = (RIG, r * width + i)
    M = {}
    for u, p in boundary.items():
        dist = [INF] * len(adj)
        dist[u] = 0
        pq = [(0, u)]
        while pq:
            d, x = heapq.heappop(pq)
            if d > dist[x]: continue
            for y, w in adj[x]:
                if d + w < dist[y]:
                    dist[y] = d + w
                    heapq.heappush(pq, (d + w, y))
        M[p] = {boundary[v]: dist[v] for v in boundary if v != u and dist[v] < INF}
    return prune(M)


def fewest_steps(rooms, expansions=EXPANSIONS, root=ROOT):
    n = len(rooms[root][1])
    level = {name: room_doors(mun) for name, (rec, mun) in rooms.items()}
    width = 1
    for _ in range(expansions + 1):          # the recursive diagram itself, then each expansion
        level = {name: expand(rec, level, width) for name, (rec, mun) in rooms.items()}
        width *= n
    M = level[root]
    return min(d for p, row in M.items() if p[0] == LEF for q, d in row.items() if q[0] == RIG)


def part1(text):
    return fewest_steps(parse(text))


def load(path):
    with open(path) as f:
        return f.read()


def solve(text):
    return part1(text), 0


def test():
    ex = parse(load(os.path.join(HERE, 'day12.test')))
    assert fewest_steps(ex, 0) == 40
    assert fewest_steps(ex, 1) == 222
    assert fewest_steps(ex, 8) == 19472200


if __name__ == '__main__':
    test()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day12.in')
    p1, p2 = solve(load(path))
    print(f'part 1 = {p1}')
    print(f'part 2 = {p2}')
