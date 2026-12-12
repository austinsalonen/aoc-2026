from functools import reduce
VERBOSE = __name__ == '__main__'   # the per-grid prints below only when run as a script
from collections import defaultdict

def graph(g):
    gr = []
    robots = []

    for i, row in enumerate(g):
        gr.append(row)
        for j, c in enumerate(row):
            if c == '@': robots.append((i,j))
    return gr, robots

def grids_of(lines):
    g = []
    for line in lines:
        line = line.strip()

        if line:
            g.append(line)
        else: 
            if g: yield graph(g)
            g = []
    if g: yield graph(g)

def grids(file):
    if isinstance(file, list): return grids_of(file)
    with open(file) as f:
        return grids_of(f.readlines())

def move_to_shelter(grid, robot):
    visited = set([robot])
    paths = [[robot]]

    def neighbors(x,y):
        if x > 0 and grid[x-1][y] != '#': yield (x-1,y)
        if x < len(grid)-1 and grid[x+1][y] != '#': yield (x+1, y)
        if y > 0 and grid[x][y-1] != '#': yield (x,y-1)
        if y < len(grid[x]) and grid[x][y+1] != '#': yield (x,y+1)

    while True:
        p = paths.pop(0)
        x,y = p[-1]
        
        ns = [n for n in neighbors(x,y) if n not in visited]
        for n in ns:
            if grid[n[0]][n[1]] == 'S': 
                #print(f'{robot=}: {len(p)=}')
                return len(p)
            visited.add(n)
            next_path = p.copy()
            next_path.append(n)
            paths.append(next_path)

def move_to_shelters(grid, robots):
    return sum(move_to_shelter(grid, r) for r in robots)

def step_count(g):
    mvs = move_to_shelters(g[0], g[1])
    if VERBOSE: print(f'{mvs=}')
    return mvs

def steps(file):
    for g in grids(file):
        yield step_count(g)

def part1(file):
    return reduce(lambda x,y: x*y, steps(file), 1)

if __name__ == '__main__':
    assert 48384 == part1('day10.test') 
    print(f'part 1 = {part1("day10.in")}')

# --- part 2: broadcast mode ---------------------------------------------------
# Every chamber holds one robot and one shelter and is sealed off from the
# others, so a broadcast word drives independent automata in lockstep.  The
# search state is the tuple of robot cells; the answer is the shortest word that
# lands the tuple on the all-shelters tuple.  Plain BFS over the joint space is
# fine for small products but the 12-robot region (17**12 states) needs A* with
# an exact heuristic: for every k-subset of chambers, precompute (backward BFS)
# the true minimum word length that finishes just those robots from every joint
# configuration; the max over subsets is admissible and consistent.

import heapq, itertools

DIRS = ((0,1), (0,-1), (1,0), (-1,0))

def chamber(grid, robot):
    """Flood-fill the robot's chamber. Returns (shape key, (trans, start, shelter))
    where trans[cell][d] is the cell reached by instruction d (same cell if blocked)."""
    seen = {robot}
    cells = [robot]
    q = [robot]
    while q:
        x, y = q.pop()
        for dx, dy in DIRS:
            n = (x+dx, y+dy)
            if grid[n[0]][n[1]] != '#' and n not in seen:
                seen.add(n); cells.append(n); q.append(n)
    cells.sort()
    idx = {c: i for i, c in enumerate(cells)}
    trans = [[idx.get((x+dx, y+dy), i) for dx, dy in DIRS] for i, (x, y) in enumerate(cells)]
    start = idx[robot]
    shelter = next(i for i, (x, y) in enumerate(cells) if grid[x][y] == 'S')
    ox, oy = cells[0]
    key = (tuple((x-ox, y-oy) for x, y in cells), start, shelter)
    return key, (trans, start, shelter)

def pattern_db(chambers):
    """Exact distance-to-goal for every joint state of these chambers (backward BFS).
    Returns (dist list, strides) with state index = sum(cell_i * stride_i)."""
    sizes = [len(t) for t, _, _ in chambers]
    strides = []
    m = 1
    for s in reversed(sizes):
        strides.append(m); m *= s
    strides.reverse()
    N = m
    pred = [[] for _ in range(N)]
    for st in range(N):
        rem, cells = st, []
        for s in strides:
            cells.append(rem // s); rem %= s
        for d in range(4):
            n = sum(chambers[i][0][c][d] * strides[i] for i, c in enumerate(cells))
            pred[n].append(st)
    goal = sum(ch[2] * strides[i] for i, ch in enumerate(chambers))
    dist = [None] * N
    dist[goal] = 0
    q = [goal]
    for s in q:
        for p in pred[s]:
            if dist[p] is None:
                dist[p] = dist[s] + 1; q.append(p)
    return dist, strides

def broadcast_count(grid, robots, max_table=5000):
    ch = list(dict(chamber(grid, r) for r in robots).values())  # dedupe identical chambers
    n, size = len(ch), len(ch[0][0])
    k = 1
    while k < n and size ** (k+1) <= max_table: k += 1
    tables = [(sub,) + pattern_db([ch[i] for i in sub]) for sub in itertools.combinations(range(n), k)]

    def h(st):
        return max(d[sum(st[i] * s for i, s in zip(sub, strides))] for sub, d, strides in tables)

    start = tuple(s for _, s, _ in ch)
    goal = tuple(sh for _, _, sh in ch)
    best = {start: 0}
    pq = [(h(start), 0, start)]
    while pq:
        _, g, st = heapq.heappop(pq)
        if g > best[st]: continue
        if st == goal: return g
        for d in range(4):
            nxt = tuple(ch[i][0][p][d] for i, p in enumerate(st))
            if g + 1 < best.get(nxt, 1 << 30):
                best[nxt] = g + 1
                heapq.heappush(pq, (g + 1 + h(nxt), g + 1, nxt))

def broadcast_counts(file):
    for grid, robots in grids(file):
        c = broadcast_count(grid, robots)
        if VERBOSE: print(f'{c=}')
        yield c

def part2(file):
    return reduce(lambda x,y: x*y, broadcast_counts(file), 1)

if __name__ == '__main__':
    assert 11424 == part2('day10.test')
    print(f'part 2 = {part2("day10.in")}')


# --- ../harness.py contract: load(path) -> handle, solve(handle) -> (part1, part2) ---
def load(path):
    with open(path) as f:
        return f.readlines()

def solve(lines):
    return part1(lines), part2(lines)
