"""Day 9.  `python3 day09.py [input]` runs the example tests then prints both answers;
../harness.py imports load/solve.  Reference implementation for cross-checking.

Part 1 reasons about cells: each '.' may be any of the six pieces, and a piece is
ruled out when a neighbour cannot or must connect to it.  Repeat to a fixed point.

Part 2 reasons about edges: every non-'#' cell lies on one closed loop, so each has
exactly two live edges out of four.  An edge between adjacent cells is on, off or
undecided; '#' cells and the border force edges off and a known piece fixes all four
of its edges.  Two rules are propagated to a fixed point:
  degree      a cell with two live edges turns the rest off; a cell with only two
              possible edges turns them both on
  single loop an undecided edge whose ends are already joined by a path would close
              a loop early, so it is off, unless it is the very last edge
If anything is still undecided, guess one edge and backtrack.  The examples and the
puzzle input all close without a guess.
"""
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

TIME = {'.': 0, '#': 0, '|': 2, '-': 3, 'F': 5, '7': 7, 'L': 11, 'J': 13}


def print_time(rows):
    return sum(TIME[ch] * (1 + r + 1000 * c) for r, row in enumerate(rows) for c, ch in enumerate(row))


# ---------------------------------------------------------------- part 1 --

class Cell():
    def __init__(c, row, col, char):
        c.row = row
        c.col = col
        c.value = char
        c.pvs = [char] if char != '.' else ['|', '-', 'F', '7', 'L', 'J']
        c.changed = False

    def possible_values(c, board):
        if c.value != '.': return [c.value]

        ns = list(board.neighbors(c.row, c.col))

        if not c.can_go_up(ns):
            c.remove('|')
            c.remove('L')
            c.remove('J')

        if not c.can_go_down(ns):
            c.remove('|')
            c.remove('F')
            c.remove('7')

        if not c.can_go_left(ns):
            c.remove('-')
            c.remove('7')
            c.remove('J')

        if not c.can_go_right(ns):
            c.remove('-')
            c.remove('F')
            c.remove('L')

        if c.must_go_down(ns):
            c.remove('-')
            c.remove('J')
            c.remove('L')

        if c.must_go_up(ns):
            c.remove('-')
            c.remove('F')
            c.remove('7')

        if c.must_go_left(ns):
            c.remove('|')
            c.remove('F')
            c.remove('L')

        if c.must_go_right(ns):
            c.remove('|')
            c.remove('7')
            c.remove('J')

        if len(c.pvs) == 1:
            c.value = c.pvs[0]
            c.changed = True

    def remove(c, v):
        try:
            c.pvs.remove(v)
        except:
            pass

    def must_go_down(c, ns):
        dns = [n for n in ns if n.row == (c.row+1)]
        if not any(dns):
            return False
        return dns[0].value in ['|', 'J', 'L']

    def must_go_up(c, ns):
        dns = [n for n in ns if n.row == (c.row-1)]
        if not any(dns):
            return False
        return dns[0].value in ['|', 'F', '7']

    def must_go_left(c, ns):
        dns = [n for n in ns if n.col == (c.col-1)]
        if not any(dns):
            return False
        return dns[0].value in ['-', 'F', 'L']

    def must_go_right(c, ns):
        dns = [n for n in ns if n.col == (c.col+1)]
        if not any(dns):
            return False
        return dns[0].value in ['-', '7', 'J']

    def can_go_up(c, ns):
        dns = [n for n in ns if n.row == (c.row-1)]
        if not any(dns):
            return False
        return dns[0].value in ['.', 'F', '7', '|']

    def can_go_down(c, ns):
        dns = [n for n in ns if n.row == (c.row+1)]
        if not any(dns):
            return False
        return dns[0].value in ['.', 'L', 'J', '|']

    def can_go_left(c, ns):
        dns = [n for n in ns if n.col == (c.col-1)]
        if not any(dns):
            return False
        return dns[0].value in ['.', 'L', 'F', '-']

    def can_go_right(c, ns):
        dns = [n for n in ns if n.col == (c.col+1)]
        if not any(dns):
            return False
        return dns[0].value in ['.', '7', 'J', '-']

    def __repr__(c):
        return f'({c.row}, {c.col}) => {c.value}'


class Board():
    def __init__(b, lines):
        b.obstructions = 0
        b.board = defaultdict(dict)
        for row, line in enumerate(lines):
            for col, c in enumerate(line):
                b.board[row][col] = Cell(row, col, c)
                if c == '#': b.obstructions += 1

        b.reduce()

    def reduce(b):
        while True:
            for r in b.board:
                for c in b.board[r]:
                    b.board[r][c].changed = False

            for r in b.board:
                for c in b.board[r]:
                    b.board[r][c].possible_values(b)

            if not any(1 for r in b.board for c in b.board[r] if b.board[r][c].changed):
                return

    def at(b, row, col):
        return b.board[row][col]

    def neighbors(b, row, col):
        if (row-1) in b.board:
            yield b.board[row-1][col]
        if (row+1) in b.board:
            yield b.board[row+1][col]
        if (col-1) in b.board[row]:
            yield b.board[row][col-1]
        if (col+1) in b.board[row]:
            yield b.board[row][col+1]

    def rows(b):
        return [''.join(b.board[r][c].value for c in b.board[r]) for r in b.board]

    def display(b):
        print('\n'.join(b.rows()))

    def print_time(b):
        return print_time(b.rows())


# ---------------------------------------------------------------- part 2 --

# Directions 0 up, 1 right, 2 down, 3 left; a piece is which of its four edges are live.
SHAPE = {'|': (1, 0, 1, 0), '-': (0, 1, 0, 1), 'F': (0, 1, 1, 0),
         '7': (0, 0, 1, 1), 'L': (1, 1, 0, 0), 'J': (1, 0, 0, 1)}
PIECE = {v: k for k, v in SHAPE.items()}

UNDECIDED, OFF, ON = -1, 0, 1


class Loop():
    """Edge-based single-loop solver.  Cell i = row*W + col.  Edge 2*i runs right from
    cell i, edge 2*i+1 runs down from it, so the four edges of cell i are
    up = 2*(i-W)+1, right = 2*i, down = 2*i+1, left = 2*(i-1); -1 marks a border."""

    def __init__(s, lines):
        s.H, s.W = len(lines), len(lines[0])
        H, W = s.H, s.W
        s.grid = ''.join(lines)
        s.cells = [i for i, ch in enumerate(s.grid) if ch != '#']
        s.N = len(s.cells)                         # loop length: one edge per cell
        s.edges_of = [None] * (H * W)
        for i in range(H * W):
            r, c = divmod(i, W)
            s.edges_of[i] = (2 * (i - W) + 1 if r > 0 else -1,
                             2 * i if c + 1 < W else -1,
                             2 * i + 1 if r + 1 < H else -1,
                             2 * (i - 1) if c > 0 else -1)
        s.ends = [None] * (2 * H * W)             # edge -> (cell, cell)
        for i in range(H * W):
            s.ends[2 * i] = (i, i + 1)
            s.ends[2 * i + 1] = (i, i + W)
        s.guesses = 0

    def initial(s):
        # Only edges between two non-'#' cells are real; the rest (border, '#') are off.
        state = [OFF] * (2 * s.H * s.W)
        for i in s.cells:
            for e in s.edges_of[i]:
                if e >= 0 and s.grid[s.ends[e][0]] != '#' and s.grid[s.ends[e][1]] != '#':
                    state[e] = UNDECIDED
        for i, ch in enumerate(s.grid):
            if ch in SHAPE:
                for e, want in zip(s.edges_of[i], SHAPE[ch]):
                    if e < 0:
                        if want: return None
                    elif state[e] == 1 - want:
                        return None
                    else:
                        state[e] = want
        return state

    def set(s, state, e, v, work):
        """Set edge e to v; return False on a clash.  Queues both end cells."""
        if state[e] == v: return True
        if state[e] != UNDECIDED: return False
        state[e] = v
        work.extend(s.ends[e])
        return True

    def degree(s, state, work):
        """The degree rule, driven by a worklist of cells.  False on contradiction."""
        while work:
            i = work.pop()
            if s.grid[i] == '#': continue
            on = und = 0
            for e in s.edges_of[i]:
                if e < 0: continue
                if state[e] == ON: on += 1
                elif state[e] == UNDECIDED: und += 1
            if on > 2 or on + und < 2: return False
            if und == 0: continue
            if on == 2:
                for e in s.edges_of[i]:
                    if e >= 0 and state[e] == UNDECIDED: s.set(state, e, OFF, work)
            elif on + und == 2:
                for e in s.edges_of[i]:
                    if e >= 0 and state[e] == UNDECIDED: s.set(state, e, ON, work)
        return True

    def single_loop(s, state, work):
        """The single-loop rule.  Returns False on contradiction, else the number of
        live edges; a full loop of N edges is also checked to be one component."""
        parent = list(range(s.H * s.W))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        live = 0
        for e, v in enumerate(state):
            if v == ON:
                live += 1
                a, b = find(s.ends[e][0]), find(s.ends[e][1])
                if a == b:
                    if live != s.N: return False       # closed a loop too early
                else:
                    parent[a] = b
        if live == s.N:
            root = find(s.cells[0])
            return live if all(find(i) == root for i in s.cells) else False
        if live + 1 == s.N:
            return live                                # the last edge may close the loop
        for e, v in enumerate(state):
            if v == UNDECIDED and find(s.ends[e][0]) == find(s.ends[e][1]):
                s.set(state, e, OFF, work)             # would close a loop too early
        return live

    def propagate(s, state, work):
        while True:
            if not s.degree(state, work): return False
            live = s.single_loop(state, work)
            if live is False: return False
            if not work: return live

    def search(s, state, work):
        live = s.propagate(state, work)
        if live is False: return None
        if live == s.N: return state
        e = next(e for i in s.cells for e in s.edges_of[i] if e >= 0 and state[e] == UNDECIDED)
        s.guesses += 1
        for v in (ON, OFF):
            trial = state[:]
            s.set(trial, e, v, work := [])
            found = s.search(trial, work)
            if found is not None: return found
        return None

    def solve(s):
        state = s.initial()
        if state is None: return None
        state = s.search(state, list(s.cells))
        if state is None: return None
        out = list(s.grid)
        for i in s.cells:
            out[i] = PIECE[tuple(state[e] if e >= 0 else 0 for e in s.edges_of[i])]
        return [''.join(out[r * s.W:(r + 1) * s.W]) for r in range(s.H)]


# ---------------------------------------------------------------- driver --

def parse(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def load(path):
    with open(path) as f:
        return f.read()


def solve(text):
    lines = parse(text)
    return Board(lines).print_time(), print_time(Loop(lines).solve())


EXAMPLE1 = """\
F-7#F7
L.....
F..JF.
L..7..
F.....
L-J#LJ
"""

EXAMPLE2 = """\
F7F-.....7
|||F..|L..
..||FJL-..
...LJF-..J
L..7#L..-7
F..JF-.F7|
|F7#L..|||
|||F...JLJ
||||..---7
LJLJL----J
"""


def test():
    # Examples from https://adventofcode.com/2026/day/9
    assert Board(parse(load(os.path.join(HERE, 'day09.test')))).print_time() == 1853455
    assert Loop(parse(EXAMPLE1)).solve() == parse("""\
        F-7#F7
        L7|FJ|
        FJLJFJ
        L7F7L7
        FJ|L7|
        L-J#LJ""")
    assert print_time(Loop(parse(EXAMPLE1)).solve()) == 662985
    assert print_time(Loop(parse(EXAMPLE2)).solve()) == 2663193


if __name__ == '__main__':
    test()

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'day09.in')
    a1, a2 = solve(load(path))
    print(f'part 1 = {a1}')
    print(f'part 2 = {a2}')
