# day12.S -- AoC 2026 day 12 "Warped Workshop", x86-64 AVX2, no libc.
#
# Exports the aoc.h contract: day12_load / day12_solve / day12_free.
#
# The input is a schematic: for each room type, an n x n grid of room names (its
# recursive diagram) and an n x n grid of walls and floors (its mundane diagram) with
# one door in the middle of each wall.  The workshop is room T expanded recursively
# eight times and then deployed in mundane mode, a square of n^10 cells on a side
# (n = 19 for the puzzle input).  Wanted: the fewest steps from any floor cell of the
# leftmost column to any floor cell of the rightmost column.
#
# Nothing is ever expanded.  A room is a graph on its four doors; a block of level k
# is the n x n arrangement of level k-1 blocks, with the facing doors of neighbouring
# blocks one step apart.  Level 0 is the mundane room: a breadth-first search inside
# the room from each door gives the door-to-door distances, run bit-parallel on the
# whole room at once (one dword per row, 24 rows in three ymm registers, a step is a
# shift each way plus a lane rotation each way, AND floor, AND NOT visited).
#
# For the levels above, the schematic is a maze: inside every block the doors that
# can reach another door of the block are only the four middle ones, and the graph
# of junctions between neighbouring sub-blocks is a forest.  So the shortest path
# between two doors of a block is the unique path between them, a fixed sequence of
# sub-blocks each crossed from one door to another, and its length at level k is the
# sum of the corresponding level k-1 entries plus one step per junction crossed.
# Those sequences, the routes, depend only on which door pairs are connected, so they
# are built once from the connectivity pattern and reused: level k for all room
# types is 2150 qword adds on the puzzle input.  The pattern is checked after every
# level and the routes rebuilt if it changed (the example changes it once).  Both
# assumptions are verified while the routes are built: a path reaching the outer
# wall anywhere but a middle door, or a junction seen twice, is an error, never a
# wrong answer.
#
# Building the routes for one room type.  Ten bitmaps of the n x n cells, one dword
# per row, 24 rows in three ymm: for each of the six door pairs whether the cell's room
# connects them, and for each door whether it is still alive.  Dead ends are peeled
# off bit-parallel: a door stays alive while its connected group inside the cell has at
# least two doors whose junctions are alive (a junction is alive when both its doors
# are; the outer wall counts as alive), and a round of that over the whole grid is ~250
# vector instructions.  Some 20 rounds leave the paths between the middle doors and
# nothing else (plus any cycle, which is what makes the model fail).  A breadth-first
# search over the remaining junctions from each middle door then records for every
# junction its parent and the (room type, door in, door out) of the crossing; the
# route between two middle doors of one tree is read off the parent chains up to
# their meeting junction, and if both chains arrive there through the same cell the
# two crossings of that cell become the one direct crossing.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]        maplen, text bytes, n, n^2, junction count, room count, root, n/2,
#              route pool cursor, stamp counter, n(n+1), the 4 middle junctions
#   [0x60]     DOORPOS  per door: dword offset and bit of the door cell in a bitmap
#   [0x100]    NAMEMAP  256 bytes, room name -> index, 0xFF unknown
#   [0x200]    DOORBIT  per door: the door cell as a 24-row bitmap (96 bytes)
#   [0x380]    TMASK    per door: the other three doors' bitmap
#   [0x500]    STASH    96 bytes, a frontier spilled for the rare door test
#   [0x600]    PLANES   10 x 96 bytes: the pair bitmaps and the alive-door bitmaps
#   [0xA00]    CONST    4 x 96 bytes: row 0, row n-1, column 0, column n-1 bitmaps
#   [0xB80]    PAIRB    per room type a byte: which of the six door pairs it connects
#   [0x1000]   REC      per room type 1 KiB: its recursive diagram as room indices
#   [0x11000]  OPEN     per room type 128 bytes: floor bitmap, one dword per row
#   [0x13000]  DA, DB   per room type 4 x 4 qwords of door distances, two levels
#   [0x17000]  GM       per room type 4 bytes: for each door, the bitmask of the
#                       doors it is connected to (itself included), 0 if none
#   [0x17100]  PAT      per room type a word: the 16-bit connectivity pattern
#   [0x17200]  ROUTES   per room type 6 x (dword offset, dword count, qword const)
#   [0x19000]  CELLJ    per cell its 4 junction ids (words)
#   [0x1B000]  JINC     per junction its 2 incidences (word cell*4+door, 0xFFFF none)
#   [0x1D000]  VIS, PAR, PC, ERC, QUEUE, MARK   a word per junction each
#   [0x23000]  ALIVE    per cell a byte: its doors still alive after the peeling
#   [0x23400]  PAIRC    per cell a byte: PAIRB of its room
#   [0x24000]  RPOOL    route entries: words indexing the 64 x 16 qwords of DA/DB
#   [0xA4000]  TEXT     the input followed by >= 64 zero bytes
#
# Debug builds: -Wa,--defsym,DBG_LEVELS=k stops after k levels (DB then holds level k,
# DA level k-1); -Wa,--defsym,DBG_PHASE=1/2/3 returns after the parse, the room
# searches or the first route build, for timing the phases.
#
# Error codes from solve: 1 malformed input, 2 bad grid size (n must be odd, 3..23),
#   3 more than 64 room types, 4 unknown room name, 5 a door on the outer wall other
#   than a middle one survives the peeling (it reaches another door of the outer wall,
#   so the four-door model does not apply), 6 a cycle reachable from a middle door
#   (the routes are not unique), 7 route pool full, 8 no path.

        .set    EXPANSIONS, 8
        .ifndef DBG_LEVELS
        .set    LEVELS,     EXPANSIONS + 1      # the recursive diagram, then 8 expansions
        .else
        .set    LEVELS,     DBG_LEVELS          # a debug build stops early (make dbg)
        .endif
        .set    MAX_TYPES,  64
        .set    MAX_SIDE,   23
        .set    INF,        0x2000000000000000
        .set    NONE,       0xFFFF

        .set    H_MAPLEN,   0
        .set    H_N,        8
        .set    H_SIDE,     16
        .set    H_NC,       24
        .set    H_J,        32
        .set    H_NT,       40
        .set    H_ROOT,     48
        .set    H_HALF,     56
        .set    H_RP,       64
        .set    H_STAMP,    72
        .set    H_HB,       80
        .set    H_TERM,     88
        .set    H_SBASE,    96
        .set    DOORPOS,    0x60
        .set    NAMEMAP,    0x100
        .set    DOORBIT,    0x200
        .set    TMASK,      0x380
        .set    STASH,      0x500
        .set    PL_TB,      0x600                   # the ten bitmaps, 96 bytes each
        .set    PL_TL,      0x660
        .set    PL_TR,      0x6C0
        .set    PL_BL,      0x720
        .set    PL_BR,      0x780
        .set    PL_LR,      0x7E0
        .set    PL_AT,      0x840
        .set    PL_AB,      0x8A0
        .set    PL_AL,      0x900
        .set    PL_AR,      0x960
        .set    CP_ROW0,    0xA00
        .set    CP_ROWLAST, 0xA60
        .set    CP_COL0,    0xAC0
        .set    CP_COLLAST, 0xB20
        .set    PAIRB,      0xB80
        .set    REC,        0x1000
        .set    REC_SH,     10
        .set    OPEN,       0x11000
        .set    DA,         0x13000
        .set    DB,         0x15000
        .set    GM,         0x17000
        .set    PAT,        0x17100
        .set    ROUTES,     0x17200
        .set    R_OFF,      0
        .set    R_CNT,      4
        .set    R_CONST,    8
        .set    CELLJ,      0x19000
        .set    JINC,       0x1B000
        .set    VIS,        0x1D000
        .set    PAR,        0x1E000
        .set    PC,         0x1F000
        .set    ERC,        0x20000
        .set    QUEUE,      0x21000
        .set    MARK,       0x22000
        .set    ALIVE,      0x23000
        .set    PAIRC,      0x23400
        .set    RPOOL,      0x24000
        .set    RPOOL_CAP,  0x40000
        .set    TEXT,       RPOOL + 2 * RPOOL_CAP

        .set    TOP,        0
        .set    BOT,        1
        .set    LEF,        2
        .set    RIG,        3

# solve's stack frame
        .set    S_P1,       0
        .set    S_P2,       8
        .set    S_T,        16
        .set    S_A,        24
        .set    S_LEVEL,    32
        .set    S_DA,       40
        .set    S_DB,       48
        .set    FRAME,      72

        .intel_syntax noprefix
        .text

        .globl  day12_load
        .type   day12_load, @function
# void *day12_load(const char *path)
day12_load:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 144                        # struct stat

        mov     eax, 2                          # open(path, O_RDONLY, 0)
        xor     esi, esi
        xor     edx, edx
        syscall
        test    rax, rax
        js      .Lfail
        mov     ebx, eax                        # fd

        mov     eax, 5                          # fstat(fd, &st)
        mov     edi, ebx
        mov     rsi, rsp
        syscall
        test    rax, rax
        js      .Lfail_close
        mov     r12, [rsp + 48]                 # st_size

        lea     r14, [r12 + TEXT + 64 + 4095]   # tables + text + slack
        and     r14, -4096
        mov     eax, 9                          # mmap(0, len, RW, PRIVATE|ANON|POPULATE, -1, 0)
        xor     edi, edi
        mov     rsi, r14
        mov     edx, 3
        mov     r10d, 0x8022
        mov     r8, -1
        xor     r9d, r9d
        syscall
        cmp     rax, -4095
        jae     .Lfail_close
        mov     r15, rax                        # h
        mov     [r15 + H_MAPLEN], r14

        xor     r13d, r13d                      # bytes read so far
.Lread:
        cmp     r13, r12
        jae     .Lread_done
        xor     eax, eax                        # read(fd, h+TEXT+got, size-got)
        mov     edi, ebx
        lea     rsi, [r15 + TEXT + r13]
        mov     rdx, r12
        sub     rdx, r13
        syscall
        test    rax, rax
        jle     .Lread_done
        add     r13, rax
        jmp     .Lread
.Lread_done:
        mov     eax, 3                          # close(fd)
        mov     edi, ebx
        syscall
        mov     [r15 + H_N], r13
        mov     rax, r15
.Ldone:
        add     rsp, 144
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret
.Lfail_close:
        mov     eax, 3
        mov     edi, ebx
        syscall
.Lfail:
        xor     eax, eax
        jmp     .Ldone
        .size   day12_load, .-day12_load


        .globl  day12_solve
        .type   day12_solve, @function
# int day12_solve(void *h, int64_t *part1, int64_t *part2)
day12_solve:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, FRAME
        mov     r14, rdi                        # h
        mov     [rsp + S_P1], rsi
        mov     [rsp + S_P2], rdx

# ---- per-call state: every name unknown, no door bits, clean stamps and patterns
        vpcmpeqd ymm0, ymm0, ymm0
        vpxor   ymm1, ymm1, ymm1
        lea     rdi, [r14 + NAMEMAP]
        mov     ecx, 8
1:      vmovdqa [rdi], ymm0
        add     rdi, 32
        dec     ecx
        jnz     1b
        lea     rdi, [r14 + DOORBIT]            # DOORBIT .. PAIRB
        mov     ecx, 0xE00 / 32
2:      vmovdqa [rdi], ymm1
        add     rdi, 32
        dec     ecx
        jnz     2b
        lea     rdi, [r14 + VIS]
        mov     ecx, 0x1000 / 32
3:      vmovdqa [rdi], ymm1
        add     rdi, 32
        dec     ecx
        jnz     3b
        lea     rdi, [r14 + MARK]
        mov     ecx, 0x1000 / 32
4:      vmovdqa [rdi], ymm1
        add     rdi, 32
        dec     ecx
        jnz     4b
        lea     rdi, [r14 + PAT]
        vmovdqa [rdi], ymm1
        vmovdqa [rdi + 32], ymm1
        vmovdqa [rdi + 64], ymm1
        vmovdqa [rdi + 96], ymm1
        mov     qword ptr [r14 + H_STAMP], 0

# ---- parse: Room "X":, a blank line, n rows of names, a blank line, n rows of #/.
        lea     r8, [r14 + TEXT]
        mov     r9, [r14 + H_N]
        add     r9, r8                          # end of text
        xor     r15d, r15d                      # room types so far
        xor     r13d, r13d                      # n, 0 until the first grid
        vpbroadcastb ymm14, byte ptr [rip + ch_dot]
        vpbroadcastb ymm13, byte ptr [rip + ch_hash]
.Lroom:
        cmp     r8, r9
        jae     .Lparse_done
        cmp     byte ptr [r8], '\n'
        jne     1f
        inc     r8                              # blank line between rooms
        jmp     .Lroom
1:      cmp     r15d, MAX_TYPES
        jae     .Lerr3
        cmp     dword ptr [r8], 0x6D6F6F52      # "Room"
        jne     .Lerr1
        cmp     word ptr [r8 + 4], 0x2220       # ' "'
        jne     .Lerr1
        cmp     dword ptr [r8 + 7], 0x0A0A3A22  # "\":\n\n"
        jne     .Lerr1
        movzx   eax, byte ptr [r8 + 6]          # the name
        add     r8, 11
        cmp     byte ptr [r14 + NAMEMAP + rax], 0xFF
        jne     .Lerr1                          # defined twice
        mov     [r14 + NAMEMAP + rax], r15b
        test    r13d, r13d
        jnz     2f
        xor     ecx, ecx                        # n: the first row's length
3:      cmp     byte ptr [r8 + rcx], '\n'
        je      4f
        inc     ecx
        cmp     ecx, MAX_SIDE
        jbe     3b
        jmp     .Lerr2
4:      cmp     ecx, 3
        jb      .Lerr2
        test    ecx, 1
        jz      .Lerr2                          # odd, so that a wall has a middle
        mov     r13d, ecx
2:
# the recursive diagram: n rows of n names, kept as bytes for now (32 copied per row,
# the next row overwrites the excess; REC has room for the last row's)
        mov     rdi, r15
        shl     rdi, REC_SH
        lea     rdi, [r14 + REC + rdi]
        mov     ecx, r13d
5:      vmovdqu ymm0, [r8]
        vmovdqu [rdi], ymm0
        cmp     byte ptr [r8 + r13], '\n'
        jne     .Lerr1
        lea     r8, [r8 + r13 + 1]
        add     rdi, r13
        dec     ecx
        jnz     5b
        cmp     byte ptr [r8], '\n'
        jne     .Lerr1
        inc     r8
# the mundane diagram: n rows of n walls and floors -> one dword of floor bits per row
        mov     rdi, r15
        shl     rdi, 7
        lea     rdi, [r14 + OPEN + rdi]
        mov     edx, -1
        bzhi    edx, edx, r13d                  # the n low bits
        mov     ecx, r13d
6:      vmovdqu ymm0, [r8]
        vpcmpeqb ymm1, ymm0, ymm14              # floor
        vpcmpeqb ymm2, ymm0, ymm13              # wall
        vpor    ymm2, ymm2, ymm1
        vpmovmskb eax, ymm1
        vpmovmskb esi, ymm2
        andn    esi, esi, edx                   # a cell that is neither
        jnz     .Lerr1
        and     eax, edx
        mov     [rdi], eax
        movzx   eax, byte ptr [r8 + r13]
        cmp     al, '\n'
        je      7f
        test    al, al                          # the last row may end the file
        jnz     .Lerr1
7:      lea     r8, [r8 + r13 + 1]
        add     rdi, 4
        dec     ecx
        jnz     6b
        inc     r15d
        jmp     .Lroom
.Lparse_done:
        test    r15d, r15d
        jz      .Lerr1
        mov     [r14 + H_NT], r15
        mov     [r14 + H_SIDE], r13
        mov     eax, r13d
        imul    eax, r13d
        mov     [r14 + H_NC], rax               # n^2 cells
        lea     eax, [r13 + 1]
        imul    eax, r13d
        mov     [r14 + H_HB], rax               # n(n+1) vertical junctions, then as many horizontal
        add     eax, eax
        mov     [r14 + H_J], rax
        mov     eax, r13d
        shr     eax, 1
        mov     [r14 + H_HALF], rax
        movzx   eax, byte ptr [r14 + NAMEMAP + 'T']
        cmp     al, 0xFF
        je      .Lerr4
        mov     [r14 + H_ROOT], rax

# ---- names to room indices, 32 cells at a time: NAMEMAP is six 16-byte tables, one
# per high nibble 2..7, so vpshufb on the low nibble and a blend per table does it
        vmovdqa ymm8, [rip + nib_lo]
        vmovdqa ymm9, [rip + nib_hi]
        vbroadcasti128 ymm10, [r14 + NAMEMAP + 0x20]
        vbroadcasti128 ymm11, [r14 + NAMEMAP + 0x30]
        vbroadcasti128 ymm12, [r14 + NAMEMAP + 0x40]
        vbroadcasti128 ymm13, [r14 + NAMEMAP + 0x50]
        vbroadcasti128 ymm14, [r14 + NAMEMAP + 0x60]
        vbroadcasti128 ymm15, [r14 + NAMEMAP + 0x70]
        mov     rcx, [r14 + H_NC]
        lea     rdi, [r14 + REC]
        xor     ebp, ebp                        # room type
.Ltr_type:
        xor     esi, esi
.Ltr_chunk:
        vmovdqu ymm0, [rdi + rsi]
        vpand   ymm1, ymm0, ymm8                # low nibbles
        vpand   ymm2, ymm0, ymm9                # high nibbles
        vpcmpeqb ymm3, ymm3, ymm3               # 0xFF: unknown so far
        vpcmpeqb ymm4, ymm2, [rip + hi20]
        vpshufb ymm5, ymm10, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm2, [rip + hi30]
        vpshufb ymm5, ymm11, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm2, [rip + hi40]
        vpshufb ymm5, ymm12, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm2, [rip + hi50]
        vpshufb ymm5, ymm13, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm2, [rip + hi60]
        vpshufb ymm5, ymm14, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm2, [rip + hi70]
        vpshufb ymm5, ymm15, ymm1
        vpblendvb ymm3, ymm3, ymm5, ymm4
        vpcmpeqb ymm4, ymm4, ymm4
        vpcmpeqb ymm4, ymm3, ymm4               # still unknown
        vpmovmskb eax, ymm4
        mov     edx, ecx
        sub     edx, esi                        # cells left in this diagram
        cmp     edx, 32
        jae     1f
        bzhi    eax, eax, edx
1:      test    eax, eax
        jnz     .Lerr4
        vmovdqu [rdi + rsi], ymm3
        add     esi, 32
        cmp     esi, ecx
        jb      .Ltr_chunk
        add     rdi, 1 << REC_SH
        inc     ebp
        cmp     ebp, r15d
        jb      .Ltr_type

# ---- the grid's junctions.  Vertical junction (r, c), r in 0..n, c in 0..n-1, is the
# wall segment above cell (r, c): id r*n + c.  Horizontal junction (r, c), c in 0..n,
# is the segment left of cell (r, c): id n(n+1) + r(n+1) + c.  For cell k = r*n + c:
# top k, bottom k + n, left n(n+1) + k + r, right one more.
        lea     rdi, [r14 + CELLJ]
        mov     r8, [r14 + H_HB]
        xor     ecx, ecx                        # cell
        xor     edx, edx                        # row
        xor     esi, esi                        # column
        mov     rbx, [r14 + H_NC]
.Lcj:   mov     [rdi], cx
        lea     eax, [rcx + r13]
        mov     [rdi + 2], ax
        lea     eax, [r8 + rcx]
        add     eax, edx
        mov     [rdi + 4], ax
        inc     eax
        mov     [rdi + 6], ax
        add     rdi, 8
        inc     ecx
        inc     esi
        cmp     esi, r13d
        jb      1f
        xor     esi, esi
        inc     edx
1:      cmp     rcx, rbx
        jb      .Lcj
# JINC: the one or two (cell, door) incidences of every junction
        lea     rdi, [r14 + JINC]
        vpcmpeqd ymm0, ymm0, ymm0
        mov     ecx, 0x2000 / 32
2:      vmovdqa [rdi], ymm0
        add     rdi, 32
        dec     ecx
        jnz     2b
        lea     rsi, [r14 + CELLJ]
        xor     ecx, ecx                        # cell*4 + door, also the CELLJ word index
        mov     rbx, [r14 + H_NC]
        shl     rbx, 2
3:      movzx   eax, word ptr [rsi + rcx*2]
        lea     rdx, [r14 + JINC + rax*4]
        cmp     word ptr [rdx], NONE
        jne     4f
        mov     [rdx], cx
        jmp     5f
4:      mov     [rdx + 2], cx
5:      inc     ecx
        cmp     rcx, rbx
        jb      3b
# the four middle doors of the block, as junctions
        mov     rax, [r14 + H_HALF]             # h
        mov     [r14 + H_TERM + 2*TOP], ax      # top:    vertical junction (0, h)
        mov     rcx, [r14 + H_NC]
        add     rcx, rax
        mov     [r14 + H_TERM + 2*BOT], cx      # bottom: vertical junction (n, h)
        lea     rcx, [r13 + 1]
        imul    rcx, rax
        add     rcx, [r14 + H_HB]
        mov     [r14 + H_TERM + 2*LEF], cx      # left:   horizontal junction (h, 0)
        add     rcx, r13
        mov     [r14 + H_TERM + 2*RIG], cx      # right:  horizontal junction (h, n)
# DOORPOS: where each door cell sits in a 24-row bitmap (dword offset, bit)
        mov     ecx, 1
        shlx    ecx, ecx, eax                   # 1 << h
        mov     dword ptr [r14 + DOORPOS + 8*TOP], 0
        mov     [r14 + DOORPOS + 8*TOP + 4], ecx
        lea     edx, [r13 - 1]
        shl     edx, 2
        mov     [r14 + DOORPOS + 8*BOT], edx
        mov     [r14 + DOORPOS + 8*BOT + 4], ecx
        lea     edx, [rax*4]
        mov     [r14 + DOORPOS + 8*LEF], edx
        mov     dword ptr [r14 + DOORPOS + 8*LEF + 4], 1
        mov     [r14 + DOORPOS + 8*RIG], edx
        lea     esi, [r13 - 1]
        mov     ecx, 1
        shlx    ecx, ecx, esi
        mov     [r14 + DOORPOS + 8*RIG + 4], ecx
# DOORBIT[a]: that one bit; TMASK[a]: the other three doors
        xor     ecx, ecx
6:      mov     edx, [r14 + DOORPOS + rcx*8]
        mov     eax, [r14 + DOORPOS + rcx*8 + 4]
        imul    esi, ecx, 96
        add     esi, edx
        or      [r14 + DOORBIT + rsi], eax
        inc     ecx
        cmp     ecx, 4
        jb      6b
        lea     rsi, [r14 + DOORBIT]
        vmovdqa ymm0, [rsi]
        vpor    ymm0, ymm0, [rsi + 96]
        vpor    ymm0, ymm0, [rsi + 192]
        vpor    ymm0, ymm0, [rsi + 288]
        vmovdqa ymm1, [rsi + 32]
        vpor    ymm1, ymm1, [rsi + 128]
        vpor    ymm1, ymm1, [rsi + 224]
        vpor    ymm1, ymm1, [rsi + 320]
        vmovdqa ymm2, [rsi + 64]
        vpor    ymm2, ymm2, [rsi + 160]
        vpor    ymm2, ymm2, [rsi + 256]
        vpor    ymm2, ymm2, [rsi + 352]
        xor     ecx, ecx
7:      imul    edx, ecx, 96
        vmovdqa ymm3, [rsi + rdx]
        vpandn  ymm3, ymm3, ymm0
        vmovdqa [r14 + TMASK + rdx], ymm3
        vmovdqa ymm3, [rsi + rdx + 32]
        vpandn  ymm3, ymm3, ymm1
        vmovdqa [r14 + TMASK + rdx + 32], ymm3
        vmovdqa ymm3, [rsi + rdx + 64]
        vpandn  ymm3, ymm3, ymm2
        vmovdqa [r14 + TMASK + rdx + 64], ymm3
        inc     ecx
        cmp     ecx, 4
        jb      7b
# the outer wall as bitmaps: row 0, row n-1, column 0, column n-1
        mov     dword ptr [r14 + CP_ROW0], -1
        lea     eax, [r13 - 1]
        mov     dword ptr [r14 + CP_ROWLAST + rax*4], -1
        mov     ecx, 1
        shlx    ecx, ecx, eax                   # bit n-1
        vmovd   xmm0, ecx
        vpbroadcastd ymm0, xmm0
        vpcmpeqd ymm1, ymm1, ymm1
        vpsrld  ymm1, ymm1, 31                  # bit 0
        vmovdqa [r14 + CP_COL0], ymm1
        vmovdqa [r14 + CP_COL0 + 32], ymm1
        vmovdqa [r14 + CP_COL0 + 64], ymm1
        vmovdqa [r14 + CP_COLLAST], ymm0
        vmovdqa [r14 + CP_COLLAST + 32], ymm0
        vmovdqa [r14 + CP_COLLAST + 64], ymm0

        .ifdef  DBG_PHASE
        .if     DBG_PHASE == 1
        jmp     .Lfinish_dbg                    # timing build: parse and tables only
        .endif
        .endif
# ---- level 0: inside each room, the walking distance from each door to the others.
# Bit-parallel breadth-first search: rows are dwords, 8 per ymm, 3 ymm for 24 rows.
#   ymm0-2 frontier, ymm3-5 visited, ymm6/7 lane rotations, ymm12-14 the new frontier
        vmovdqa ymm6, [rip + idx_up]
        vmovdqa ymm7, [rip + idx_down]
        mov     qword ptr [rsp + S_T], 0
.Lbfs_type:
        mov     rax, [rsp + S_T]
        shl     rax, 7
        lea     rsi, [r14 + OPEN + rax]         # floor bitmap of this room
        lea     rbx, [r14 + DA + rax]           # its 4 x 4 distances
        mov     qword ptr [rsp + S_A], 0
.Lbfs_src:
        mov     rcx, [rsp + S_A]                # the source door a
        mov     rax, rcx
        shl     rax, 5
        vmovdqa ymm0, [rip + inf4]
        vmovdqa [rbx + rax], ymm0               # row a: unreachable
        lea     rax, [rax + rcx*8]
        mov     qword ptr [rbx + rax], 0        # but itself
        mov     eax, [r14 + DOORPOS + rcx*8]
        mov     edx, [r14 + DOORPOS + rcx*8 + 4]
        test    [rsi + rax], edx
        jz      .Lbfs_done                      # the door is a wall: no distances
        imul    eax, ecx, 96
        lea     rdi, [r14 + TMASK + rax]
        lea     rdx, [r14 + DOORBIT + rax]
        vmovdqa ymm0, [rdx]
        vmovdqa ymm1, [rdx + 32]
        vmovdqa ymm2, [rdx + 64]
        vmovdqa ymm3, ymm0
        vmovdqa ymm4, ymm1
        vmovdqa ymm5, ymm2
        xor     ebp, ebp                        # steps
        xor     r12d, r12d                      # doors found
.Lbfs_step:
        vpslld  ymm12, ymm0, 1                  # the cell to the right
        vpsrld  ymm15, ymm0, 1                  # and to the left
        vpor    ymm12, ymm12, ymm15
        vpslld  ymm13, ymm1, 1
        vpsrld  ymm15, ymm1, 1
        vpor    ymm13, ymm13, ymm15
        vpslld  ymm14, ymm2, 1
        vpsrld  ymm15, ymm2, 1
        vpor    ymm14, ymm14, ymm15
        vpermd  ymm8, ymm6, ymm0                # row r <- row r-1 (lane 0 <- lane 7, fixed below)
        vpermd  ymm9, ymm6, ymm1
        vpermd  ymm10, ymm6, ymm2
        vpblendd ymm11, ymm10, ymm9, 0x01       # lane 0 comes from the register before
        vpor    ymm14, ymm14, ymm11
        vpblendd ymm11, ymm9, ymm8, 0x01
        vpor    ymm13, ymm13, ymm11
        vpand   ymm11, ymm8, [rip + not_lane0]  # nothing above row 0
        vpor    ymm12, ymm12, ymm11
        vpermd  ymm8, ymm7, ymm0                # row r <- row r+1 (lane 7 <- lane 0, fixed below)
        vpermd  ymm9, ymm7, ymm1
        vpermd  ymm10, ymm7, ymm2
        vpblendd ymm11, ymm8, ymm9, 0x80        # lane 7 comes from the register after
        vpor    ymm12, ymm12, ymm11
        vpblendd ymm11, ymm9, ymm10, 0x80
        vpor    ymm13, ymm13, ymm11
        vpor    ymm14, ymm14, ymm10             # row 23 is beyond the room, a wall
        vpand   ymm12, ymm12, [rsi]             # floor only
        vpand   ymm13, ymm13, [rsi + 32]
        vpand   ymm14, ymm14, [rsi + 64]
        vpandn  ymm12, ymm3, ymm12              # not yet visited
        vpandn  ymm13, ymm4, ymm13
        vpandn  ymm14, ymm5, ymm14
        vpor    ymm15, ymm12, ymm13
        vpor    ymm15, ymm15, ymm14
        vptest  ymm15, ymm15
        jz      .Lbfs_done                      # nothing new: the rest is unreachable
        inc     ebp
        vpor    ymm3, ymm3, ymm12
        vpor    ymm4, ymm4, ymm13
        vpor    ymm5, ymm5, ymm14
        vmovdqa ymm0, ymm12
        vmovdqa ymm1, ymm13
        vmovdqa ymm2, ymm14
        vpand   ymm15, ymm12, [rdi]             # a door among the new cells?
        vpand   ymm11, ymm13, [rdi + 32]
        vpor    ymm15, ymm15, ymm11
        vpand   ymm11, ymm14, [rdi + 64]
        vpor    ymm15, ymm15, ymm11
        vptest  ymm15, ymm15
        jz      .Lbfs_step
        vmovdqa [r14 + STASH], ymm12            # rarely: which one
        vmovdqa [r14 + STASH + 32], ymm13
        vmovdqa [r14 + STASH + 64], ymm14
        mov     rcx, [rsp + S_A]
        shl     rcx, 5
        add     rcx, rbx                        # row a
        xor     edx, edx                        # door b
1:      cmp     rdx, [rsp + S_A]
        je      2f
        mov     rax, INF
        cmp     qword ptr [rcx + rdx*8], rax
        jne     2f                              # found earlier
        mov     eax, [r14 + DOORPOS + rdx*8]
        mov     r8d, [r14 + DOORPOS + rdx*8 + 4]
        test    [r14 + STASH + rax], r8d
        jz      2f
        mov     [rcx + rdx*8], rbp
        inc     r12d
2:      inc     edx
        cmp     edx, 4
        jb      1b
        cmp     r12d, 3
        jb      .Lbfs_step
.Lbfs_done:
        inc     qword ptr [rsp + S_A]
        cmp     qword ptr [rsp + S_A], 4
        jb      .Lbfs_src
        inc     qword ptr [rsp + S_T]
        mov     rax, [rsp + S_T]
        cmp     rax, [r14 + H_NT]
        jb      .Lbfs_type

# ---- the levels above: routes from the connectivity pattern, then sums along them
        .ifdef  DBG_PHASE
        .if     DBG_PHASE == 2
        jmp     .Lfinish_dbg                    # timing build: up to the room searches
        .endif
        .endif
        lea     rsi, [r14 + DA]
        mov     [rsp + S_DA], rsi
        lea     rax, [r14 + DB]
        mov     [rsp + S_DB], rax
        call    patterns
        call    build_topology
        test    eax, eax
        jnz     .Lsolve_ret
        .ifdef  DBG_PHASE
        .if     DBG_PHASE == 3
        jmp     .Lfinish_dbg                    # timing build: up to the routes
        .endif
        .endif
        mov     qword ptr [rsp + S_LEVEL], 0
.Llevel:
        mov     rsi, [rsp + S_DA]               # the sub-blocks' distances (route entries index all of it)
        mov     rdi, [rsp + S_DB]               # this level's, one room type at a time
        lea     r12, [rip + pair_a]
        lea     r13, [rip + pair_b]
        xor     r15d, r15d                      # room type
        vmovdqa ymm0, [rip + inf4]
.Llv_type:
        vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        vmovdqa [rdi + 64], ymm0
        vmovdqa [rdi + 96], ymm0
        mov     qword ptr [rdi], 0
        mov     qword ptr [rdi + 40], 0
        mov     qword ptr [rdi + 80], 0
        mov     qword ptr [rdi + 120], 0
        imul    eax, r15d, 96
        lea     r8, [r14 + ROUTES + rax]
        xor     ecx, ecx                        # door pair
.Llv_pair:
        mov     edx, [r8 + R_CNT]
        mov     rax, [r8 + R_CONST]             # crossings - 1, or INF for no route
        mov     r9d, [r8 + R_OFF]
        lea     r9, [r14 + RPOOL + r9*2]
        xor     r10d, r10d
        mov     ebx, edx
        shr     ebx, 1
        jz      2f
1:      movzx   r11d, word ptr [r9]             # two sub-block crossings per iteration
        add     rax, [rsi + r11*8]
        movzx   r11d, word ptr [r9 + 2]
        add     r10, [rsi + r11*8]
        add     r9, 4
        dec     ebx
        jnz     1b
2:      test    edx, 1
        jz      3f
        movzx   r11d, word ptr [r9]
        add     rax, [rsi + r11*8]
3:      add     rax, r10
        movzx   edx, byte ptr [r12 + rcx]
        movzx   ebx, byte ptr [r13 + rcx]
        lea     r11d, [rbx + rdx*4]
        mov     [rdi + r11*8], rax
        lea     r11d, [rdx + rbx*4]
        mov     [rdi + r11*8], rax
        add     r8, 16
        inc     ecx
        cmp     ecx, 6
        jb      .Llv_pair
        add     rdi, 128
        inc     r15d
        cmp     r15, [r14 + H_NT]
        jb      .Llv_type
        inc     qword ptr [rsp + S_LEVEL]
        cmp     qword ptr [rsp + S_LEVEL], LEVELS
        jae     .Lfinish
        mov     rsi, [rsp + S_DB]
        call    patterns                        # did any room's connectivity change?
        test    eax, eax
        jz      4f
        call    build_topology
        test    eax, eax
        jnz     .Lsolve_ret
4:      mov     rax, [rsp + S_DA]
        mov     rcx, [rsp + S_DB]
        mov     [rsp + S_DA], rcx
        mov     [rsp + S_DB], rax
        jmp     .Llevel

.Lfinish:
        mov     rdi, [rsp + S_DB]
        mov     rax, [r14 + H_ROOT]
        shl     rax, 7
        add     rax, rdi
        mov     rax, [rax + (LEF*4 + RIG)*8]
        mov     rcx, INF
        cmp     rax, rcx
        jae     .Lerr8
        mov     rdx, [rsp + S_P1]
        mov     [rdx], rax
        mov     rdx, [rsp + S_P2]
        mov     qword ptr [rdx], 0              # the final day has one question
.Lfinish_dbg:
        xor     eax, eax
.Lsolve_ret:
        vzeroupper
        add     rsp, FRAME
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.Lerr1: mov     eax, 1
        jmp     .Lsolve_ret
.Lerr2: mov     eax, 2
        jmp     .Lsolve_ret
.Lerr3: mov     eax, 3
        jmp     .Lsolve_ret
.Lerr4: mov     eax, 4
        jmp     .Lsolve_ret
.Lerr8: mov     eax, 8
        jmp     .Lsolve_ret
        .size   day12_solve, .-day12_solve


# patterns: from the distances at rsi, PAT[t] (bit a*4+b set when door a reaches door
# b) and GM[t][a] (the doors a is connected to, or 0 if only itself).
# Also PAIRB[t].  eax = 1 if any PAT changed.  Clobbers rax, rcx, rdx, rdi, r8, r9, ymm0-3, ymm7.
patterns:
        vmovdqa ymm7, [rip + inf4]
        xor     r8d, r8d
        xor     ecx, ecx
1:      mov     rdx, rcx
        shl     rdx, 7
        add     rdx, rsi
        vpcmpeqq ymm0, ymm7, [rdx]
        vpcmpeqq ymm1, ymm7, [rdx + 32]
        vpcmpeqq ymm2, ymm7, [rdx + 64]
        vpcmpeqq ymm3, ymm7, [rdx + 96]
        vmovmskpd eax, ymm0
        vmovmskpd edx, ymm1
        shl     edx, 4
        or      eax, edx
        vmovmskpd edx, ymm2
        shl     edx, 8
        or      eax, edx
        vmovmskpd edx, ymm3
        shl     edx, 12
        or      eax, edx
        not     eax
        and     eax, 0xFFFF                     # the finite entries
        mov     edx, 0x08CE                     # bits 1, 2, 3, 6, 7, 11: T-B T-L T-R B-L B-R L-R
        pext    edx, eax, edx
        mov     [r14 + PAIRB + rcx], dl
        cmp     [r14 + PAT + rcx*2], ax
        je      2f
        mov     r8d, 1
        mov     [r14 + PAT + rcx*2], ax
2:      xor     edx, edx
3:      mov     edi, eax
        and     edi, 15                         # row a
        popcnt  r9d, edi
        cmp     r9d, 2
        jae     4f
        xor     edi, edi                        # a door connected to nothing
4:      lea     r9, [rdx + rcx*4]
        mov     [r14 + GM + r9], dil
        shr     eax, 4
        inc     edx
        cmp     edx, 4
        jb      3b
        inc     ecx
        cmp     rcx, [r14 + H_NT]
        jb      1b
        mov     eax, r8d
        ret


# One round of peeling on bitmap slice j (rows 8j..8j+7).  X_a: door a alive and on
# an alive junction (the row above / below / the column left / right has the facing
# door alive, or there is no neighbour).  Q_ab: both of a pair alive and connected.
# keep_a: some pair inside a's group is alive.  Rows already updated in this round
# are used as they are; peeling is monotone, so the fixpoint is the same.
        .macro  PEEL_SLICE j
        vpermd  ymm0, ymm6, [r14 + PL_AB + \j*32]       # bottom doors of the row above
        .if \j == 0
        vpor    ymm0, ymm0, [r14 + CP_ROW0]             # nothing above row 0: alive
        .else
        vpermd  ymm1, ymm6, [r14 + PL_AB + (\j-1)*32]
        vpblendd ymm0, ymm0, ymm1, 0x01
        .endif
        vpand   ymm8, ymm0, [r14 + PL_AT + \j*32]       # X_T
        vpermd  ymm0, ymm7, [r14 + PL_AT + \j*32]       # top doors of the row below
        .if \j < 2
        vpermd  ymm1, ymm7, [r14 + PL_AT + (\j+1)*32]
        vpblendd ymm0, ymm0, ymm1, 0x80
        .endif
        vpor    ymm0, ymm0, [r14 + CP_ROWLAST + \j*32]
        vpand   ymm9, ymm0, [r14 + PL_AB + \j*32]       # X_B
        vmovdqa ymm0, [r14 + PL_AR + \j*32]             # right doors of the column left
        vpslld  ymm0, ymm0, 1
        vpor    ymm0, ymm0, [r14 + CP_COL0 + \j*32]
        vpand   ymm10, ymm0, [r14 + PL_AL + \j*32]      # X_L
        vmovdqa ymm0, [r14 + PL_AL + \j*32]             # left doors of the column right
        vpsrld  ymm0, ymm0, 1
        vpor    ymm0, ymm0, [r14 + CP_COLLAST + \j*32]
        vpand   ymm11, ymm0, [r14 + PL_AR + \j*32]      # X_R
        vpand   ymm0, ymm8, ymm9
        vpand   ymm0, ymm0, [r14 + PL_TB + \j*32]       # Q_TB
        vpand   ymm1, ymm8, ymm10
        vpand   ymm1, ymm1, [r14 + PL_TL + \j*32]       # Q_TL
        vpand   ymm2, ymm8, ymm11
        vpand   ymm2, ymm2, [r14 + PL_TR + \j*32]       # Q_TR
        vpand   ymm3, ymm9, ymm10
        vpand   ymm3, ymm3, [r14 + PL_BL + \j*32]       # Q_BL
        vpand   ymm4, ymm9, ymm11
        vpand   ymm4, ymm4, [r14 + PL_BR + \j*32]       # Q_BR
        vpand   ymm5, ymm10, ymm11
        vpand   ymm5, ymm5, [r14 + PL_LR + \j*32]       # Q_LR
        # keep_T = Q_TB | Q_TL | Q_TR | P_TB & (Q_BL | Q_BR) | P_TL & Q_LR
        vpor    ymm12, ymm0, ymm1
        vpor    ymm12, ymm12, ymm2
        vpor    ymm13, ymm3, ymm4
        vpand   ymm13, ymm13, [r14 + PL_TB + \j*32]
        vpor    ymm12, ymm12, ymm13
        vpand   ymm13, ymm5, [r14 + PL_TL + \j*32]
        vpor    ymm12, ymm12, ymm13
        vmovdqa ymm13, [r14 + PL_AT + \j*32]
        vpandn  ymm15, ymm12, ymm13                     # removed this round
        vpor    ymm14, ymm14, ymm15
        vpand   ymm13, ymm13, ymm12
        vmovdqa [r14 + PL_AT + \j*32], ymm13
        # keep_B = Q_TB | Q_BL | Q_BR | P_TB & (Q_TL | Q_TR) | P_BL & Q_LR
        vpor    ymm12, ymm0, ymm3
        vpor    ymm12, ymm12, ymm4
        vpor    ymm13, ymm1, ymm2
        vpand   ymm13, ymm13, [r14 + PL_TB + \j*32]
        vpor    ymm12, ymm12, ymm13
        vpand   ymm13, ymm5, [r14 + PL_BL + \j*32]
        vpor    ymm12, ymm12, ymm13
        vmovdqa ymm13, [r14 + PL_AB + \j*32]
        vpandn  ymm15, ymm12, ymm13
        vpor    ymm14, ymm14, ymm15
        vpand   ymm13, ymm13, ymm12
        vmovdqa [r14 + PL_AB + \j*32], ymm13
        # keep_L = Q_TL | Q_BL | Q_LR | P_TL & (Q_TB | Q_TR) | P_BL & Q_BR
        vpor    ymm12, ymm1, ymm3
        vpor    ymm12, ymm12, ymm5
        vpor    ymm13, ymm0, ymm2
        vpand   ymm13, ymm13, [r14 + PL_TL + \j*32]
        vpor    ymm12, ymm12, ymm13
        vpand   ymm13, ymm4, [r14 + PL_BL + \j*32]
        vpor    ymm12, ymm12, ymm13
        vmovdqa ymm13, [r14 + PL_AL + \j*32]
        vpandn  ymm15, ymm12, ymm13
        vpor    ymm14, ymm14, ymm15
        vpand   ymm13, ymm13, ymm12
        vmovdqa [r14 + PL_AL + \j*32], ymm13
        # keep_R = Q_TR | Q_BR | Q_LR | P_TR & (Q_TB | Q_TL) | P_BR & Q_BL
        vpor    ymm12, ymm2, ymm4
        vpor    ymm12, ymm12, ymm5
        vpor    ymm13, ymm0, ymm1
        vpand   ymm13, ymm13, [r14 + PL_TR + \j*32]
        vpor    ymm12, ymm12, ymm13
        vpand   ymm13, ymm3, [r14 + PL_BR + \j*32]
        vpor    ymm12, ymm12, ymm13
        vmovdqa ymm13, [r14 + PL_AR + \j*32]
        vpandn  ymm15, ymm12, ymm13
        vpor    ymm14, ymm14, ymm15
        vpand   ymm13, ymm13, ymm12
        vmovdqa [r14 + PL_AR + \j*32], ymm13
        .endm


# build_topology: the routes of every room type from PAT / GM / REC.  eax = 0 or
# an error code.  r15 = room type, r12 = its diagram, rbx = the current search's stamp.
build_topology:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r15
        sub     rsp, 40
        mov     qword ptr [r14 + H_RP], 0
        vmovdqa ymm6, [rip + idx_up]
        vmovdqa ymm7, [rip + idx_down]
        xor     r15d, r15d
.Lbt_type:
        mov     r12, r15
        shl     r12, REC_SH
        lea     r12, [r14 + REC + r12]
        imul    eax, r15d, 96
        lea     rdx, [r14 + ROUTES + rax]
        mov     rax, INF
        xor     ecx, ecx
1:      mov     qword ptr [rdx + rcx], 0        # six empty routes: no entries, INF
        mov     [rdx + rcx + 8], rax
        add     ecx, 16
        cmp     ecx, 96
        jb      1b

# -- which of the six door pairs each cell's room connects: a byte per cell, by a
# 64-entry table lookup (four vpshufb tables selected on the index's high two bits)
        vbroadcasti128 ymm10, [r14 + PAIRB]
        vbroadcasti128 ymm11, [r14 + PAIRB + 16]
        vbroadcasti128 ymm12, [r14 + PAIRB + 32]
        vbroadcasti128 ymm13, [r14 + PAIRB + 48]
        vmovdqa ymm8, [rip + nib_lo]
        vmovdqa ymm9, [rip + hi30]              # 0x30: the high two bits of a 6-bit index
        mov     rcx, [r14 + H_NC]
        xor     esi, esi
2:      vmovdqu ymm0, [r12 + rsi]
        vpand   ymm1, ymm0, ymm8
        vpand   ymm2, ymm0, ymm9
        vpshufb ymm3, ymm10, ymm1
        vpshufb ymm4, ymm11, ymm1
        vpcmpeqb ymm5, ymm2, [rip + hi10]
        vpblendvb ymm3, ymm3, ymm4, ymm5
        vpshufb ymm4, ymm12, ymm1
        vpcmpeqb ymm5, ymm2, [rip + hi20]
        vpblendvb ymm3, ymm3, ymm4, ymm5
        vpshufb ymm4, ymm13, ymm1
        vpcmpeqb ymm5, ymm2, ymm9
        vpblendvb ymm3, ymm3, ymm4, ymm5
        vmovdqu [r14 + PAIRC + rsi], ymm3
        add     esi, 32
        cmp     esi, ecx
        jb      2b
# -- the six pair bitmaps: bit k of a row's bytes becomes the row's dword in bitmap k
        mov     eax, [r14 + H_SIDE]
        mov     edx, -1
        bzhi    edx, edx, eax                   # the n low bits
        lea     rsi, [r14 + PAIRC]
        xor     ecx, ecx                        # row
3:      vmovdqu ymm0, [rsi]
        vpsllw  ymm1, ymm0, 7
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_TB + rcx*4], eax
        vpsllw  ymm1, ymm0, 6
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_TL + rcx*4], eax
        vpsllw  ymm1, ymm0, 5
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_TR + rcx*4], eax
        vpsllw  ymm1, ymm0, 4
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_BL + rcx*4], eax
        vpsllw  ymm1, ymm0, 3
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_BR + rcx*4], eax
        vpsllw  ymm1, ymm0, 2
        vpmovmskb eax, ymm1
        and     eax, edx
        mov     [r14 + PL_LR + rcx*4], eax
        add     rsi, [r14 + H_SIDE]
        inc     ecx
        cmp     rcx, [r14 + H_SIDE]
        jb      3b
# -- a door is alive if its room connects it to another door
        xor     ecx, ecx
4:      vmovdqa ymm0, [r14 + PL_TB + rcx]
        vmovdqa ymm1, [r14 + PL_TL + rcx]
        vmovdqa ymm2, [r14 + PL_TR + rcx]
        vmovdqa ymm3, [r14 + PL_BL + rcx]
        vmovdqa ymm4, [r14 + PL_BR + rcx]
        vmovdqa ymm5, [r14 + PL_LR + rcx]
        vpor    ymm8, ymm0, ymm1
        vpor    ymm8, ymm8, ymm2
        vmovdqa [r14 + PL_AT + rcx], ymm8
        vpor    ymm8, ymm0, ymm3
        vpor    ymm8, ymm8, ymm4
        vmovdqa [r14 + PL_AB + rcx], ymm8
        vpor    ymm8, ymm1, ymm3
        vpor    ymm8, ymm8, ymm5
        vmovdqa [r14 + PL_AL + rcx], ymm8
        vpor    ymm8, ymm2, ymm4
        vpor    ymm8, ymm8, ymm5
        vmovdqa [r14 + PL_AR + rcx], ymm8
        add     ecx, 32
        cmp     ecx, 96
        jb      4b

# -- peel the dead ends: a door stays alive while its group has two doors on alive
# junctions.  ymm14 collects the bits removed in a round; stop when there are none.
.Lpeel:
        vpxor   ymm14, ymm14, ymm14
        PEEL_SLICE 0
        PEEL_SLICE 1
        PEEL_SLICE 2
        vptest  ymm14, ymm14
        jnz     .Lpeel

# -- an outer-wall door still alive is one that reaches another outer-wall door
        mov     rcx, [r14 + H_HALF]
        mov     eax, 1
        shlx    eax, eax, ecx
        not     eax                             # every bit but the middle
        test    [r14 + PL_AT], eax
        jnz     .Lbt_err5
        mov     rdx, [r14 + H_SIDE]
        dec     rdx
        test    [r14 + PL_AB + rdx*4], eax
        jnz     .Lbt_err5
        mov     eax, 1
        shlx    eax, eax, edx                   # bit n-1
        xor     edx, edx
5:      cmp     edx, ecx
        je      6f
        test    byte ptr [r14 + PL_AL + rdx*4], 1
        jnz     .Lbt_err5
        test    [r14 + PL_AR + rdx*4], eax
        jnz     .Lbt_err5
6:      inc     edx
        cmp     rdx, [r14 + H_SIDE]
        jb      5b

# -- the alive doors per cell as a byte: spread each bitmap row to 32 bytes
        vmovdqa ymm8, [rip + spread]
        vmovdqa ymm9, [rip + bitsel]
        lea     rdi, [r14 + ALIVE]
        xor     ecx, ecx
7:      vpbroadcastd ymm0, dword ptr [r14 + PL_AT + rcx*4]
        vpshufb ymm0, ymm0, ymm8
        vpand   ymm0, ymm0, ymm9
        vpcmpeqb ymm0, ymm0, ymm9
        vpand   ymm0, ymm0, [rip + bytes01]
        vpbroadcastd ymm1, dword ptr [r14 + PL_AB + rcx*4]
        vpshufb ymm1, ymm1, ymm8
        vpand   ymm1, ymm1, ymm9
        vpcmpeqb ymm1, ymm1, ymm9
        vpand   ymm1, ymm1, [rip + bytes02]
        vpor    ymm0, ymm0, ymm1
        vpbroadcastd ymm1, dword ptr [r14 + PL_AL + rcx*4]
        vpshufb ymm1, ymm1, ymm8
        vpand   ymm1, ymm1, ymm9
        vpcmpeqb ymm1, ymm1, ymm9
        vpand   ymm1, ymm1, [rip + bytes04]
        vpor    ymm0, ymm0, ymm1
        vpbroadcastd ymm1, dword ptr [r14 + PL_AR + rcx*4]
        vpshufb ymm1, ymm1, ymm8
        vpand   ymm1, ymm1, ymm9
        vpcmpeqb ymm1, ymm1, ymm9
        vpand   ymm1, ymm1, [rip + bytes08]
        vpor    ymm0, ymm0, ymm1
        vmovdqu [rdi], ymm0
        add     rdi, [r14 + H_SIDE]
        inc     ecx
        cmp     rcx, [r14 + H_SIDE]
        jb      7b

# -- the searches from the four middle doors
        mov     rax, [r14 + H_STAMP]
        mov     [r14 + H_SBASE], rax            # stamps above this belong to this room type
        xor     ecx, ecx
.Lbt_term:
        mov     [rsp + 16], rcx
        movzx   edi, word ptr [r14 + H_TERM + rcx*2]
        mov     esi, ecx
        call    try_source
        test    eax, eax
        jnz     .Lbt_ret
        mov     rcx, [rsp + 16]
        inc     ecx
        cmp     ecx, 4
        jb      .Lbt_term
        inc     r15d
        cmp     r15, [r14 + H_NT]
        jb      .Lbt_type
        xor     eax, eax
.Lbt_ret:
        add     rsp, 40
        pop     r15
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.Lbt_err5:
        mov     eax, 5
        jmp     .Lbt_ret


# One door of a cell: the alive junctions reachable through it.  esi = cell*4 + door
# or NONE, edi = the junction being expanded, ecx/edx/eax/ebp scratch.
        .macro  EXPAND
        cmp     esi, NONE
        je      9f
        mov     ecx, esi
        shr     ecx, 2                          # the cell
        and     esi, 3                          # the door we came in by
        movzx   edx, byte ptr [r12 + rcx]       # its room type
        lea     eax, [rsi + rdx*4]
        movzx   eax, byte ptr [r14 + GM + rax]  # the doors it is connected to
        and     al, [r14 + ALIVE + rcx]         # that survived the peeling
        btr     eax, esi
        test    eax, eax
        jz      9f
        shl     edx, 4
        lea     edx, [rdx + rsi*4]              # type*16 + in*4: the crossing, minus the exit
2:      tzcnt   esi, eax                        # exit door b
        blsr    eax, eax
        lea     ebp, [rsi + rcx*4]
        movzx   ebp, word ptr [r14 + CELLJ + rbp*2]     # junction y
        cmp     [r14 + VIS + rbp*2], bx
        jne     3f
        cmp     bp, [r14 + PAR + rdi*2]         # our parent
        je      4f
        cmp     [r14 + PC + rbp*2], cx          # or reached through this same cell
        je      4f
        mov     eax, 6                          # neither: a cycle
        jmp     .Lts_ret
3:      mov     [r14 + VIS + rbp*2], bx
        mov     [r14 + PAR + rbp*2], di
        mov     [r14 + PC + rbp*2], cx
        add     edx, esi
        mov     [r14 + ERC + rbp*2], dx
        sub     edx, esi
        mov     [r8 + r10*2], bp
        inc     r10d
4:      test    eax, eax
        jnz     2b
9:
        .endm

# try_source: a breadth-first search over the alive junctions from middle door edi
# (index esi), unless it is dead or already reached, then the routes between the
# middle doors of its component.  eax = 0 or an error.
try_source:
        movzx   eax, word ptr [r14 + VIS + rdi*2]
        cmp     rax, [r14 + H_SBASE]
        ja      .Lts_ok                         # part of a component already searched
        movzx   eax, word ptr [r14 + JINC + rdi*4]      # its single (cell, door)
        mov     ecx, eax
        shr     ecx, 2
        and     eax, 3
        movzx   edx, byte ptr [r14 + ALIVE + rcx]
        bt      edx, eax
        jnc     .Lts_ok                         # the door leads nowhere
        mov     ebx, [r14 + H_STAMP]
        inc     ebx
        mov     [r14 + H_STAMP], ebx            # this search's stamp
        lea     r8, [r14 + QUEUE]
        mov     [r8], di
        xor     r9d, r9d                        # head
        mov     r10d, 1                         # tail
        mov     [r14 + VIS + rdi*2], bx
        mov     word ptr [r14 + PAR + rdi*2], NONE
        mov     word ptr [r14 + PC + rdi*2], NONE
.Lq_pop:
        cmp     r9d, r10d
        jae     .Lq_done
        movzx   edi, word ptr [r8 + r9*2]
        inc     r9d
        mov     r11d, [r14 + JINC + rdi*4]      # its two incidences
        movzx   esi, r11w
        EXPAND
        mov     esi, r11d
        shr     esi, 16
        EXPAND
        jmp     .Lq_pop
.Lq_done:
        lea     r8, [rip + pair_a]
        lea     r9, [rip + pair_b]
        xor     ecx, ecx
.Lpairs:
        movzx   edi, byte ptr [r8 + rcx]
        movzx   esi, byte ptr [r9 + rcx]
        movzx   edx, word ptr [r14 + H_TERM + rdi*2]
        cmp     [r14 + VIS + rdx*2], bx         # both middle doors in this component?
        jne     1f
        movzx   edx, word ptr [r14 + H_TERM + rsi*2]
        cmp     [r14 + VIS + rdx*2], bx
        jne     1f
        push    rcx
        push    r8
        push    r9
        call    route_pair
        pop     r9
        pop     r8
        pop     rcx
        test    eax, eax
        jnz     .Lts_ret
1:      inc     ecx
        cmp     ecx, 6
        jb      .Lpairs
.Lts_ok:
        xor     eax, eax
.Lts_ret:
        ret


# route_pair: the route between middle doors edi < esi (pair index ecx) of room type
# r15, from the parent chains of the last search.  eax = 0 or 7 (pool full).
route_pair:
        mov     eax, [r14 + H_STAMP]
        inc     eax
        mov     [r14 + H_STAMP], eax            # marks the chain from door i to the root
        movzx   edx, word ptr [r14 + H_TERM + rdi*2]
        mov     r8d, edx
1:      mov     [r14 + MARK + rdx*2], ax
        movzx   edx, word ptr [r14 + PAR + rdx*2]
        cmp     edx, NONE
        jne     1b
        mov     r9, [r14 + H_RP]                # the route starts here
        mov     r10, r9
        movzx   edx, word ptr [r14 + H_TERM + rsi*2]
        mov     r11d, NONE                      # the last junction before the meeting point, u's side
2:      cmp     [r14 + MARK + rdx*2], ax
        je      3f
        cmp     r10, RPOOL_CAP
        jae     .Lrp_full
        movzx   ebp, word ptr [r14 + ERC + rdx*2]
        mov     [r14 + RPOOL + r10*2], bp
        inc     r10
        mov     r11d, edx
        movzx   edx, word ptr [r14 + PAR + rdx*2]
        jmp     2b
3:      mov     ebp, edx                        # the meeting junction
        mov     r13, r10                        # u's side ends here
        mov     edx, r8d
        mov     r8d, NONE                       # the last junction before it, i's side
4:      cmp     edx, ebp
        je      5f
        cmp     r10, RPOOL_CAP
        jae     .Lrp_full
        movzx   eax, word ptr [r14 + ERC + rdx*2]
        mov     [r14 + RPOOL + r10*2], ax
        inc     r10
        mov     r8d, edx
        movzx   edx, word ptr [r14 + PAR + rdx*2]
        jmp     4b
5:      cmp     r8d, NONE
        je      6f
        cmp     r11d, NONE
        je      6f
        movzx   eax, word ptr [r14 + PC + r8*2]
        cmp     ax, [r14 + PC + r11*2]
        jne     6f                              # the chains meet at a junction, fine
        movzx   eax, word ptr [r14 + ERC + r8*2]        # type*16 + a*4 + b1
        movzx   edx, word ptr [r14 + ERC + r11*2]       # type*16 + a*4 + b2
        and     edx, 3
        mov     ebp, eax
        and     ebp, 3
        and     eax, -16
        lea     eax, [rax + rbp*4]
        add     eax, edx                        # one crossing b1 -> b2 instead of two via a
        mov     [r14 + RPOOL + r13*2 - 2], ax
        dec     r10
6:      mov     [r14 + H_RP], r10
        imul    eax, r15d, 96
        lea     rdx, [r14 + ROUTES + rax]
        shl     ecx, 4
        add     rdx, rcx
        mov     [rdx + R_OFF], r9d
        sub     r10, r9
        mov     [rdx + R_CNT], r10d
        dec     r10
        mov     [rdx + R_CONST], r10            # one step per junction between crossings
        xor     eax, eax
        ret
.Lrp_full:
        mov     eax, 7
        ret


        .globl  day12_free
        .type   day12_free, @function
# void day12_free(void *h)
day12_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day12_free, .-day12_free


        .section .rodata
        .balign 32
idx_up:     .long   7, 0, 1, 2, 3, 4, 5, 6      # lane i <- lane i-1
idx_down:   .long   1, 2, 3, 4, 5, 6, 7, 0      # lane i <- lane i+1
not_lane0:  .long   0, -1, -1, -1, -1, -1, -1, -1
inf4:       .quad   INF, INF, INF, INF
nib_lo:     .fill   32, 1, 0x0F
nib_hi:     .fill   32, 1, 0xF0
hi10:       .fill   32, 1, 0x10
hi20:       .fill   32, 1, 0x20
hi30:       .fill   32, 1, 0x30
hi40:       .fill   32, 1, 0x40
hi50:       .fill   32, 1, 0x50
hi60:       .fill   32, 1, 0x60
hi70:       .fill   32, 1, 0x70
spread:     .byte   0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
bitsel:     .byte   1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
bytes01:    .fill   32, 1, 1
bytes02:    .fill   32, 1, 2
bytes04:    .fill   32, 1, 4
bytes08:    .fill   32, 1, 8
pair_a:     .byte   0, 0, 0, 1, 1, 2            # the six door pairs, a < b
pair_b:     .byte   1, 2, 3, 2, 3, 3
ch_dot:     .byte   '.'
ch_hash:    .byte   '#'

        .section .note.GNU-stack,"",@progbits
