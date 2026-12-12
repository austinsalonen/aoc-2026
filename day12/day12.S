# day12.S -- AoC 2026 day 12 "Warped Workshop", x86-64 AVX-512 (Zen 4), no libc.
#
# Written for an AMD Ryzen 7 255 (Zen 4): AVX-512 F/BW/VL/VBMI on ymm registers
# (vpternlogd, valignd, vpermi2b/vpermb, mask registers, kmovd to memory), BMI1/2.
# Zen 4 runs 512-bit ops as two 256-bit halves, so the vector work stays at ymm width
# but uses the new instructions and all 32 vector registers.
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
# whole room at once (one dword per row, 24 rows in three ymm registers, interleaved
# so that a row's neighbours above and below are mostly the same lane of another
# register; a step is a shift each way, two valignd, two vpternlogd per register).
# The table is symmetric and a search that reached door a already knows a's
# component, so most searches stop early or never run.
#
# For the levels above, the schematic is a maze: inside every block the doors that
# can reach another door of the block are only the four middle ones, and the graph
# of junctions between neighbouring sub-blocks is a forest.  So the shortest path
# between two doors of a block is the unique path between them, a fixed sequence of
# sub-blocks each crossed from one door to another, and its length at level k is the
# sum of the corresponding level k-1 entries plus one step per junction crossed.
# Those sequences, the routes, depend only on which door pairs are connected, so they
# are built once from the connectivity pattern and reused: level k for all room
# types is 2150 qword adds on the puzzle input, run from a flat program of records.  The pattern is checked after every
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
# are; the outer wall counts as alive), and a round of that over the whole grid is
# ~120 instructions, almost all vpternlogd, with the alive bitmaps held in ymm16-27.
# Some 20 rounds leave the paths between the middle doors and nothing else (plus any
# cycle, which is what makes the model fail).  A depth-first search over what is left
# from the first live middle door keeps its path from the root (one crossing, room
# type / door in / door out, per cell); reaching another middle door, the path is
# that route.  Along a corridor the next cell comes from one table load (FIRSTF), so
# the walk is not a chain of dependent lookups.  The route between two non-root
# middle doors is read off their two routes from the root: they agree up to a cell
# both leave by different doors, which becomes one direct crossing, then the tails.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]        maplen, text bytes, n, n^2, junction count, room count, root, n/2,
#              route pool cursor, stamp counter, n(n+1), the 4 middle junctions
#   [0x60]     DOORPOS  per door: dword offset and bit of the door cell in a bitmap
#   [0x100]    NAMEMAP  256 bytes, room name -> index, 0xFF unknown
#   [0x200]    DOORBIT  per door: the door cell as a 24-row bitmap (96 bytes)
#   [0x380]    TMASK    per door: the later doors' bitmap, in the level-0 layout
#   [0x500]    STASH    96 bytes, a frontier spilled for the rare door test
#   [0x560]    DOORPOSI DOORPOS for the level-0 layout
#   [0x580]    FTAB     16 signed bytes: FIRSTF of an exit mask (by its lowest door)
#   [0x5C0]    TROUTE   per middle door: pool offset and length of its route from the
#                       root of the current search; [0x5E0] the root's index,
#                       [0x5E8] the stamp base of the room type, [0x5F0] PROG's end;
#                       [0x5A0] the fill list's length, [0x5A8] levels that run it,
#                       [0x5B0] the four middle doors as (cell, door), words
#   [0x600]    PLANES   10 x 96 bytes: the pair bitmaps and the alive-door bitmaps
#   [0xA00]    CONST    4 x 96 bytes: row 0, row n-1, column 0, column n-1 bitmaps
#   [0xB80]    PAIRB    per room type a byte: which of the six door pairs it connects
#   [0xC00]    CP_W*    4 x 96 bytes: CONST's four sides without their middle door
#   [0xD80]    GMT      per door a 64-byte table: GM of each room type for that door
#   [0xE80]    DOORBITI DOORBIT in the level-0 layout
#   [0x1000]   REC      per room type 1 KiB: its recursive diagram as room indices
#   [0x11000]  OPEN     per room type 128 bytes: floor bitmap, one dword per row, in the
#                       level-0 layout: row 3i + j is dword 8j + i (see level 0)
#   [0x13000]  DA, DB   per room type 4 x 4 qwords of door distances, two levels
#   [0x17000]  GM       per room type 4 bytes: for each door, the bitmask of the
#                       doors it is connected to (itself included), 0 if none
#   [0x17100]  PAT      per room type a word: the 16-bit connectivity pattern
#   [0x17200]  ROUTES   per room type 6 x (dword offset, dword count, qword const)
#   [0x1D000]  VIS      a word per junction: the stamp of the search that reached it
#   [0x1E000]  PATH     the search's current path from the root, a crossing per word
#   [0x1F000]  FIRSTF   per (cell, door) a signed byte: for the first door that entering
#                       the cell by that door leads on to, the (cell, door) across it,
#                       minus cell*4: -4n+1, 4n, -1 or 6
#   [0x23000]  ALIVE    per cell a byte: its doors still alive after the peeling
#   [0x23400]  EXITS    per (cell, door) a byte: the alive doors that entering the cell
#                       by that door leads on to
#   [0x24000]  RPOOL    route entries: words indexing the 64 x 16 qwords of DA/DB
#   [0xA4000]  CJN      per (cell, door) a dword: its junction, and in the high word the
#                       (cell, door) on the junction's other side (0xFFFF: outer wall)
#   [0xA8000]  QUEUE    the junction search's stack: per open cell its exits left (byte),
#                       type*16 + entry door*4 (word at +2), cell*4 (word at +4),
#                       its depth on the path (word at +6)
#   [0xAC000]  PROG     the level program: the fill list (words: table offsets of the
#                       pairs with no route, which must read infinity), then at +0x800
#                       per routed (room type, door pair) a 16-byte record (crossings / 4
#                       rounded up, the two table offsets, the constant) and the
#                       crossings as byte offsets into DA/DB, padded with offset 0
#   [0x12F000] TEXT     the input followed by >= 64 zero bytes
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
        .set    H_SBASE,    0x5E8
        .set    H_PEND,     0x5F0
        .set    H_FILLN,    0x5A0                   # entries in the fill list
        .set    H_FILLLV,   0x5A8                   # levels that still run it
        .set    PROG_REC,   0x800                   # the records start here; the fill list before
        .set    DOORPOS,    0x60
        .set    NAMEMAP,    0x100
        .set    DOORBIT,    0x200
        .set    TMASK,      0x380                   # level-0 layout (rows interleaved)
        .set    DOORBITI,   0xE80                   # DOORBIT in the level-0 layout
        .set    DOORPOSI,   0x560                   # DOORPOS in the level-0 layout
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
        .set    CP_WT,      0xC00                   # the outer wall but its middle doors, per side
        .set    CP_WB,      0xC60
        .set    CP_WL,      0xCC0
        .set    CP_WR,      0xD20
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
        .set    H_TINC,     0x5B0                   # the middle doors as (cell, door), 4 words
        .set    VIS,        0x1D000
        .set    PATH,       0x1E000
        .set    FIRSTF,     0x1F000                 # per (cell, door): first exit's far side - cell*4
        .set    FTAB,       0x580                   # FIRSTF by exit mask, 16 signed bytes
        .set    TROUTE,     0x5C0                   # per middle door: its route from the root (offset, count)
        .set    TROOT,      0x5E0
        .set    ALIVE,      0x23000
        .set    EXITS,      0x23400
        .set    GMT,         0xD80                   # GM transposed: per door a 64-byte table by room type
        .set    RPOOL,      0x24000
        .set    RPOOL_CAP,  0x40000
        .set    CJN,        RPOOL + 2 * RPOOL_CAP   # per (cell, door): junction | other side << 16
        .set    QUEUE,      CJN + 0x4000            # the search's stack of open cells
        .set    PROG,       QUEUE + 0x4000          # the level program
        .set    PROG_CAP,   2 * RPOOL_CAP + MAX_TYPES * 6 * 24
        .set    TEXT,       (PROG + PROG_CAP + 0xFFF) & ~0xFFF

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
        lea     r11, [rip + rowpos]
        xor     r10d, r10d                      # row
6:      vmovdqu ymm0, [r8]
        vpcmpeqb ymm1, ymm0, ymm14              # floor
        vpcmpeqb ymm2, ymm0, ymm13              # wall
        vpor    ymm2, ymm2, ymm1
        vpmovmskb eax, ymm1
        vpmovmskb esi, ymm2
        andn    esi, esi, edx                   # a cell that is neither
        jnz     .Lerr1
        and     eax, edx
        movzx   esi, byte ptr [r11 + r10]
        mov     [rdi + rsi], eax
        inc     r10d
        movzx   eax, byte ptr [r8 + r13]
        cmp     al, '\n'
        je      7f
        test    al, al                          # the last row may end the file
        jnz     .Lerr1
7:      lea     r8, [r8 + r13 + 1]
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

# ---- names to room indices, 64 cells at a time: vpermi2b over NAMEMAP's first 128
# bytes (two zmm) does the lookup; a name that maps to 0xFF or has its top bit set
# (vpmovb2m) is unknown
        vmovdqu64 zmm10, [r14 + NAMEMAP]
        vmovdqu64 zmm11, [r14 + NAMEMAP + 64]
        vpternlogd zmm12, zmm12, zmm12, 0xFF
        mov     rcx, [r14 + H_NC]
        lea     rdi, [r14 + REC]
        xor     ebp, ebp                        # room type
.Ltr_type:
        xor     esi, esi
.Ltr_chunk:
        vmovdqu64 zmm0, [rdi + rsi]
        vpmovb2m k2, zmm0                       # not ASCII
        vpermi2b zmm0, zmm10, zmm11
        vpcmpeqb k1, zmm0, zmm12                # unknown name
        korq    k1, k1, k2
        kmovq   rax, k1
        mov     edx, ecx
        sub     edx, esi                        # cells left in this diagram
        cmp     edx, 64
        jae     1f
        bzhi    rax, rax, rdx
1:      test    rax, rax
        jnz     .Lerr4
        vmovdqu64 [rdi + rsi], zmm0
        add     esi, 64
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
# CJN, per (cell k, door d) a dword: that junction, and in the high word the (cell,
# door) across it: 4(k-n)+B, 4(k+n)+T, 4(k-1)+R, 4(k+1)+L, or NONE on the outer wall.
# Four cells (16 dword lanes) per zmm, a row at a time; a row's last group spills into
# the next row's cells, which that row then rewrites.
        vpbroadcastd zmm1, r13d                 # n
        mov     rbx, [r14 + H_HB]
        vpbroadcastd zmm3, ebx                  # n(n+1)
        mov     eax, 0x1111
        kmovw   k4, eax                         # door T lanes
        kshiftlw k1, k4, 1                      # door B lanes
        kshiftlw k5, k4, 3                      # door R lanes
        mov     eax, 0xCCCC
        kmovw   k6, eax                         # doors L and R
        vpxord  zmm10, zmm10, zmm10             # junction - k, row 0
        vmovdqa32 zmm10{k1}, zmm1               # B: + n
        vmovdqa32 zmm10{k6}, zmm3               # L: + n(n+1) (+ r)
        vpaddd  zmm10{k5}, zmm10, [rip + one32]{1to16}  # R: one more
        vmovdqa64 zmm8, [rip + cj_cell]         # lane l: cell l/4 of the group
        vmovdqa64 zmm9, [rip + cj_far]          # far side - 4k, but for the rows
        vpslld  zmm1, zmm1, 2                   # 4n
        vpsubd  zmm9{k4}, zmm9, zmm1            # T: 4(k-n) + 1
        vpaddd  zmm9{k1}, zmm9, zmm1            # B: 4(k+n)
        mov     eax, NONE << 16
        vpbroadcastd zmm7, eax
        mov     eax, 0x0004
        kmovw   k3, eax                         # door L of the row's first cell
        lea     eax, [r13 - 1]                  # the row's last cell n-1: its lane, its group
        mov     edx, eax
        and     edx, 3
        lea     edx, [rdx*4 + 3]
        mov     r8d, 1
        shlx    r8d, r8d, edx
        kmovw   k2, r8d                         # door R of cell n-1 within its group
        shr     eax, 2
        mov     r8d, eax                        # the group holding cell n-1
        lea     rdi, [r14 + CJN]
        xor     ecx, ecx                        # row
        xor     esi, esi                        # k of the row's first cell
.Lcj_row:
        vpbroadcastd zmm4, ecx
        vmovdqa64 zmm2, zmm10
        vpaddd  zmm2{k6}, zmm2, zmm4            # L, R: + r
        kxorw   k1, k1, k1                      # outer wall lanes in every group of the row
        test    ecx, ecx
        jnz     1f
        korw    k1, k1, k4                      # row 0: nothing above
1:      lea     eax, [r13 - 1]
        cmp     ecx, eax
        jne     2f
        kshiftlw k7, k4, 1
        korw    k1, k1, k7                      # row n-1: nothing below
2:      xor     edx, edx                        # group
        mov     eax, esi
        mov     r9d, esi
        shl     r9d, 4
        add     r9, rdi                         # CJN of the row's first cell
.Lcj_group:
        vpbroadcastd zmm4, eax
        vpaddd  zmm4, zmm4, zmm8                # k
        vpaddd  zmm5, zmm4, zmm2                # the junction
        vpslld  zmm6, zmm4, 2
        vpaddd  zmm6, zmm6, zmm9                # the far side
        vpslld  zmm6, zmm6, 16
        vpord   zmm6, zmm6, zmm5
        kmovw   k7, k1
        test    edx, edx
        jnz     3f
        korw    k7, k7, k3                      # the row's first cell: nothing left
3:      cmp     edx, r8d
        jne     4f
        korw    k7, k7, k2                      # the row's last cell: nothing right
4:      vpord   zmm6{k7}, zmm5, zmm7            # NONE across the outer wall
        vmovdqu64 [r9], zmm6
        add     r9, 64
        add     eax, 4
        inc     edx
        cmp     edx, r8d
        jbe     .Lcj_group
        add     esi, r13d
        inc     ecx
        cmp     ecx, r13d
        jb      .Lcj_row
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
        lea     ecx, [rax*4]                    # and as (cell, door): top 4h + T
        mov     [r14 + H_TINC + 2*TOP], cx
        lea     edx, [r13 - 1]
        imul    edx, r13d
        add     edx, eax
        lea     ecx, [rdx*4 + BOT]              # bottom 4((n-1)n + h) + B
        mov     [r14 + H_TINC + 2*BOT], cx
        mov     edx, r13d
        imul    edx, eax
        lea     ecx, [rdx*4 + LEF]              # left 4hn + L
        mov     [r14 + H_TINC + 2*LEF], cx
        lea     edx, [rdx + r13 - 1]
        lea     ecx, [rdx*4 + RIG]              # right 4(hn + n - 1) + R
        mov     [r14 + H_TINC + 2*RIG], cx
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
# DOORBIT[a]: that one bit; TMASK[a]: the doors after a (a level-0 search from door a
# looks only for those; the table is symmetric).  DOORPOSI / DOORBITI: the same in
# the level-0 layout.
        xor     ecx, ecx
        lea     r8, [rip + rowpos]
6:      mov     edx, [r14 + DOORPOS + rcx*8]
        mov     eax, [r14 + DOORPOS + rcx*8 + 4]
        imul    esi, ecx, 96
        add     esi, edx
        or      [r14 + DOORBIT + rsi], eax
        shr     edx, 2
        movzx   edx, byte ptr [r8 + rdx]
        mov     [r14 + DOORPOSI + rcx*8], edx
        mov     [r14 + DOORPOSI + rcx*8 + 4], eax
        imul    esi, ecx, 96
        add     esi, edx
        or      [r14 + DOORBITI + rsi], eax
        inc     ecx
        cmp     ecx, 4
        jb      6b
        vpxor   ymm0, ymm0, ymm0                # TMASK[3] is empty (zero filled)
        vpxor   ymm1, ymm1, ymm1
        vpxor   ymm2, ymm2, ymm2
        mov     edx, 3 * 96
7:      vpor    ymm0, ymm0, [r14 + DOORBITI + rdx]
        vpor    ymm1, ymm1, [r14 + DOORBITI + rdx + 32]
        vpor    ymm2, ymm2, [r14 + DOORBITI + rdx + 64]
        sub     edx, 96
        vmovdqa [r14 + TMASK + rdx], ymm0
        vmovdqa [r14 + TMASK + rdx + 32], ymm1
        vmovdqa [r14 + TMASK + rdx + 64], ymm2
        jnz     7b
# FTAB: an exit mask -> the (cell, door) across its lowest door, relative to cell*4
        lea     edx, [r13*4]                    # 4n
        mov     ecx, 1
        sub     ecx, edx                        # T: 4(k-n) + B
        mov     byte ptr [r14 + FTAB], 0
        mov     eax, 1
9:      test    eax, 1
        jz      1f
        mov     [r14 + FTAB + rax], cl          # lowest door T
        jmp     4f
1:      test    eax, 2
        jz      2f
        mov     [r14 + FTAB + rax], dl          # B: 4(k+n) + T
        jmp     4f
2:      test    eax, 4
        jz      3f
        mov     byte ptr [r14 + FTAB + rax], -1 # L: 4(k-1) + R
        jmp     4f
3:      mov     byte ptr [r14 + FTAB + rax], 6  # R: 4(k+1) + L
4:      inc     eax
        cmp     eax, 16
        jb      9b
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
        xor     ecx, ecx                        # the sides without their middle door
8:      vmovdqa ymm0, [r14 + DOORBIT + 0*96 + rcx]
        vpandn  ymm0, ymm0, [r14 + CP_ROW0 + rcx]
        vmovdqa [r14 + CP_WT + rcx], ymm0
        vmovdqa ymm0, [r14 + DOORBIT + 1*96 + rcx]
        vpandn  ymm0, ymm0, [r14 + CP_ROWLAST + rcx]
        vmovdqa [r14 + CP_WB + rcx], ymm0
        vmovdqa ymm0, [r14 + DOORBIT + 2*96 + rcx]
        vpandn  ymm0, ymm0, [r14 + CP_COL0 + rcx]
        vmovdqa [r14 + CP_WL + rcx], ymm0
        vmovdqa ymm0, [r14 + DOORBIT + 3*96 + rcx]
        vpandn  ymm0, ymm0, [r14 + CP_COLLAST + rcx]
        vmovdqa [r14 + CP_WR + rcx], ymm0
        add     ecx, 32
        cmp     ecx, 96
        jb      8b

        .ifdef  DBG_PHASE
        .if     DBG_PHASE == 1
        jmp     .Lfinish_dbg                    # timing build: parse and tables only
        .endif
        .endif
# ---- level 0: inside each room, the walking distance from each door to the others.
# Bit-parallel breadth-first search: rows are dwords, 8 per ymm, 3 ymm for 24 rows,
# interleaved: register j lane i holds row 3i + j.  Then the row above a row of R1 is
# the same lane of R0, of R2 the same lane of R1, and only R0's (R2 one lane down) and
# the row below R2's (R0 one lane up) need a valignd.  A step: the frontier F doubled
# (vpaddd, a left shift that any ALU pipe runs) and shifted right, ORed with the rows
# above and below and ANDed with U, the floor not yet visited (two vpternlogd), then
# U &= ~new.  The table is symmetric, so the search from door a only looks for doors
# b > a, and door 3 needs no search at all.  A search that reached door a already
# knows a's component: the search from a then stops at the last later door in it,
# never runs out the floor, and does not run at all if there is none.  Two steps per
# loop trip, swapping the roles of ymm0-2 / ymm8-10.
#   ymm0-2 / ymm8-10 frontier, ymm3-5 U, ymm11/14/15 scratch, ymm16 zero,
#   r13 the source door, r12 doors still to find, ebp steps
        .macro  BFS_STEP f0, f1, f2, n0, n1, n2, chk
        valignd ymm14, ymm\f2, ymm16, 7          # above R0: R2 one lane down
        valignd ymm11, ymm16, ymm\f0, 1          # below R2: R0 one lane up
        vpaddd  ymm\n0, ymm\f0, ymm\f0           # the cell to the right
        vpsrld  ymm15, ymm\f0, 1                 # and to the left
        vpternlogd ymm\n0, ymm15, ymm14, 0xFE    # OR of three
        vpternlogd ymm\n0, ymm\f1, ymm3, 0xA8    # (A | below) & U: the new frontier
        vpaddd  ymm\n1, ymm\f1, ymm\f1
        vpsrld  ymm15, ymm\f1, 1
        vpternlogd ymm\n1, ymm15, ymm\f0, 0xFE
        vpternlogd ymm\n1, ymm\f2, ymm4, 0xA8
        vpaddd  ymm\n2, ymm\f2, ymm\f2
        vpsrld  ymm15, ymm\f2, 1
        vpternlogd ymm\n2, ymm15, ymm\f1, 0xFE
        vpternlogd ymm\n2, ymm11, ymm5, 0xA8
        vpandn  ymm3, ymm\n0, ymm3               # visited
        vpandn  ymm4, ymm\n1, ymm4
        vpandn  ymm5, ymm\n2, ymm5
        .if \chk                                # anything new?  (every other step: a step
        vpternlogd ymm14, ymm\n0, ymm\n1, 0xFE   # past an empty frontier finds nothing)
        vpor    ymm14, ymm14, ymm\n2
        vptest  ymm14, ymm14
        jz      .Lbfs_done                      # no: the rest is unreachable
        .endif
        inc     ebp
        vpand   ymm15, ymm\n0, [rdi]             # a door b > a among the new cells?
        vpternlogd ymm15, ymm\n1, [rdi + 32], 0xF8       # A | B & C
        vpternlogd ymm15, ymm\n2, [rdi + 64], 0xF8
        vptest  ymm15, ymm15
        jz      1f
        vmovdqa [r14 + STASH], ymm\n0            # rarely: which one
        vmovdqa [r14 + STASH + 32], ymm\n1
        vmovdqa [r14 + STASH + 64], ymm\n2
        call    bfs_found
        test    r12d, r12d
        jz      .Lbfs_done
1:
        .endm

        vpxord  ymm16, ymm16, ymm16
        mov     qword ptr [rsp + S_T], 0
.Lbfs_type:
        mov     rax, [rsp + S_T]
        shl     rax, 7
        lea     rsi, [r14 + OPEN + rax]         # floor bitmap of this room
        lea     rbx, [r14 + DA + rax]           # its 4 x 4 distances
        vmovdqa ymm0, [rip + inf4]              # unreachable, but each door from itself
        vmovdqa [rbx], ymm0
        vmovdqa [rbx + 32], ymm0
        vmovdqa [rbx + 64], ymm0
        vmovdqa [rbx + 96], ymm0
        xor     eax, eax
        mov     [rbx], rax
        mov     [rbx + 40], rax
        mov     [rbx + 80], rax
        mov     [rbx + 120], rax
        xor     r13d, r13d                      # the source door a
        xor     r10d, r10d                      # nibble x: the doors search x reached
.Lbfs_src:
        mov     eax, [r14 + DOORPOSI + r13*8]
        mov     edx, [r14 + DOORPOSI + r13*8 + 4]
        test    [rsi + rax], edx
        jz      .Lbfs_done                      # the door is a wall: no distances
        imul    eax, r13d, 96
        lea     rdi, [r14 + TMASK + rax]
        lea     rdx, [r14 + DOORBITI + rax]
        vmovdqa ymm0, [rdx]
        vmovdqa ymm1, [rdx + 32]
        vmovdqa ymm2, [rdx + 64]
        vpandn  ymm3, ymm0, [rsi]               # U: floor, not the source
        vpandn  ymm4, ymm1, [rsi + 32]
        vpandn  ymm5, ymm2, [rsi + 64]
        xor     ebp, ebp                        # steps
        lea     ecx, [r13*4 + r13]
        bts     r10d, ecx                       # this search reaches its own door
        mov     r12d, 3
        sub     r12d, r13d                      # doors to find, if a's component is new
        xor     edx, edx                        # an earlier search x that reached door a
1:      cmp     edx, r13d                       # knows a's component: look for only the
        jae     .Lbfs_step                      # later doors it holds; none, no search
        lea     ecx, [rdx*4]
        shrx    r8d, r10d, ecx
        and     r8d, 15
        bt      r8d, r13d
        jc      2f
        inc     edx
        jmp     1b
2:      mov     eax, -2
        shlx    eax, eax, r13d                  # doors after a
        and     r8d, eax
        jz      .Lbfs_done
        popcnt  r12d, r8d
.Lbfs_step:
        BFS_STEP 0, 1, 2, 8, 9, 10, 0
        BFS_STEP 8, 9, 10, 0, 1, 2, 1
        jmp     .Lbfs_step
.Lbfs_done:
        inc     r13d
        cmp     r13d, 3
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
        mov     rdi, [rsp + S_DB]               # DB's diagonal; DA's is level 0's (also 0)
        xor     eax, eax
        xor     ecx, ecx
5:      mov     [rdi], rax
        mov     [rdi + 40], rax
        mov     [rdi + 80], rax
        mov     [rdi + 120], rax
        sub     rdi, -128
        inc     ecx
        cmp     rcx, [r14 + H_NT]
        jb      5b
        mov     qword ptr [rsp + S_LEVEL], 0
# A level runs the program: per record, the constant plus the crossings' entries of
# the level below, four per trip in two chains, stored at [a][b] and [b][a].
.Llevel:
        mov     rsi, [rsp + S_DA]               # the sub-blocks' distances
        mov     rdi, [rsp + S_DB]               # this level's
        cmp     qword ptr [r14 + H_FILLLV], 0
        je      7f
        dec     qword ptr [r14 + H_FILLLV]
        mov     rcx, [r14 + H_FILLN]
        mov     rax, INF
        lea     r9, [r14 + PROG]
        test    ecx, ecx
        jz      7f
6:      movzx   edx, word ptr [r9]
        mov     [rdi + rdx], rax
        add     r9, 2
        dec     ecx
        jnz     6b
7:      lea     r9, [r14 + PROG + PROG_REC]
        mov     r10, [r14 + H_PEND]
        cmp     r9, r10
        jae     .Llv_end                        # no routes at all
.Llv_rec:
        movzx   edx, word ptr [r9]              # groups of four crossings
        movzx   r12d, word ptr [r9 + 2]         # [a][b]
        movzx   r13d, word ptr [r9 + 4]         # [b][a]
        mov     rax, [r9 + 8]                   # crossings - 1, or INF for no route
        xor     r8d, r8d
        add     r9, 16
        test    edx, edx
        jz      2f
1:      movzx   ecx, word ptr [r9]
        add     rax, [rsi + rcx]
        movzx   ebx, word ptr [r9 + 2]
        add     r8, [rsi + rbx]
        movzx   ecx, word ptr [r9 + 4]
        add     rax, [rsi + rcx]
        movzx   ebx, word ptr [r9 + 6]
        add     r8, [rsi + rbx]
        add     r9, 8
        dec     edx
        jnz     1b
2:      add     rax, r8
        mov     [rdi + r12], rax
        mov     [rdi + r13], rax
        cmp     r9, r10
        jb      .Llv_rec
.Llv_end:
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


# bfs_found: the level-0 search from door r13 (distances at rbx) has the doors in STASH
# among its frontier after ebp steps: record those after r13, both ways round, note
# them in r10d's nibble r13, and count them off r12d.  Clobbers rax, rdx, r8.
bfs_found:
        lea     edx, [r13 + 1]                  # door b
1:      mov     eax, [r14 + DOORPOSI + rdx*8]
        mov     r8d, [r14 + DOORPOSI + rdx*8 + 4]
        test    [r14 + STASH + rax], r8d
        jz      2f
        lea     eax, [rdx + r13*4]
        mov     [rbx + rax*8], rbp
        lea     eax, [r13 + rdx*4]
        mov     [rbx + rax*8], rbp
        lea     eax, [rdx + r13*4]
        bts     r10d, eax                       # door b is in a's component
        dec     r12d
2:      inc     edx
        cmp     edx, 4
        jb      1b
        ret


# patterns: from the distances at rsi, PAT[t] (bit a*4+b set when door a reaches door
# b): two vpcmpneqq against infinity on the 16 qwords, kunpckbw.  eax = 1 if any PAT
# changed.  Clobbers rax, rcx, rdx, r8, zmm7, k1, k2.
patterns:
        vpbroadcastq zmm7, [rip + inf4]
        xor     r8d, r8d
        xor     ecx, ecx
        mov     rdx, rsi
1:      vpcmpneqq k1, zmm7, [rdx]
        vpcmpneqq k2, zmm7, [rdx + 64]
        kunpckbw k1, k2, k1
        kmovw   eax, k1
        cmp     [r14 + PAT + rcx*2], ax
        je      2f
        mov     r8d, 1
        mov     [r14 + PAT + rcx*2], ax
2:      sub     rdx, -128
        inc     ecx
        cmp     rcx, [r14 + H_NT]
        jb      1b
        mov     eax, r8d
        ret


# One round of peeling on bitmap slice j (rows 8j..8j+7), the alive bitmaps held in
# ymm16-27 (AT, AB, AL, AR; three slices each).  X_a: door a alive and on an alive
# junction (the row above / below / the column left / right has the facing door
# alive, or there is no neighbour): a valignd or a shift, then one vpternlogd.
# Q_ab: both of a pair X-alive and connected, one vpternlogd.  keep_a: some pair
# inside a's group is X-alive, three vpternlogd plus the one that updates the door's
# bitmap; on a testing round (chk) a fifth folds old ^ new into ymm14.  Rows already
# updated in this round are used as they are; peeling is monotone, so the fixpoint
# is the same.
# The loop is bound by Zen 4's front end (6 ops a cycle) and its two 256-bit loads a
# cycle, so the pair bitmaps are loaded once per slice (TB ymm6, TL ymm7, TR ymm12,
# BL ymm13, BR ymm15; LR is a memory operand), the last Q to use each X overwrites
# it, and the last keep to use each P overwrites that: 39 ops a slice, 7 loads.
#   at/ab/al/ar: this slice's registers; abp: the slice above's AB (ymm28 = zero for
#   slice 0); atn: the slice below's AT (zero for slice 2)
        .macro  PEEL_SLICE j, at, ab, al, ar, abp, atn, chk
        vmovdqa ymm6, [r14 + PL_TB + \j*32]
        vmovdqa ymm7, [r14 + PL_TL + \j*32]
        vmovdqa ymm12, [r14 + PL_TR + \j*32]
        vmovdqa ymm13, [r14 + PL_BL + \j*32]
        vmovdqa ymm15, [r14 + PL_BR + \j*32]
        valignd ymm8, ymm\ab, ymm\abp, 7                 # bottom doors of the row above
        .if \j == 0
        vpternlogd ymm8, ymm\at, [r14 + CP_ROW0], 0xC8   # X_T = AT & (that | row 0)
        .else
        vpandd  ymm8, ymm8, ymm\at
        .endif
        valignd ymm9, ymm\atn, ymm\at, 1                 # top doors of the row below
        vpternlogd ymm9, ymm\ab, [r14 + CP_ROWLAST + \j*32], 0xC8   # X_B
        vpslld  ymm10, ymm\ar, 1                         # right doors of the column left
        vpternlogd ymm10, ymm\al, ymm29, 0xC8            # X_L
        vpsrld  ymm11, ymm\al, 1                         # left doors of the column right
        vpternlogd ymm11, ymm\ar, ymm30, 0xC8            # X_R
        vmovdqa ymm0, ymm6
        vpternlogd ymm0, ymm8, ymm9, 0x80                # Q_TB = P_TB & X_T & X_B
        vmovdqa ymm1, ymm7
        vpternlogd ymm1, ymm8, ymm10, 0x80               # Q_TL
        vmovdqa ymm3, ymm13
        vpternlogd ymm3, ymm9, ymm10, 0x80               # Q_BL
        vpternlogd ymm8, ymm11, ymm12, 0x80              # Q_TR (X_T no longer needed)
        vpternlogd ymm9, ymm11, ymm15, 0x80              # Q_BR
        vpternlogd ymm10, ymm11, [r14 + PL_LR + \j*32], 0x80        # Q_LR
        # keep_T = P_TB & (Q_BL | Q_BR) | Q_TB | Q_TL | P_TL & Q_LR | Q_TR
        vmovdqa ymm2, ymm6
        vpternlogd ymm2, ymm3, ymm9, 0xE0                # A & (B | C)
        vpternlogd ymm2, ymm0, ymm1, 0xFE                # A | B | C
        vpternlogd ymm2, ymm10, ymm7, 0xF8               # A | B & C
        .if \chk
        vmovdqa64 ymm11, ymm\at
        .endif
        vpternlogd ymm\at, ymm2, ymm8, 0xE0              # AT &= keep_T
        .if \chk
        vpternlogd ymm14, ymm11, ymm\at, 0xF6            # removed: A | B ^ C
        .endif
        # keep_B = P_TB & (Q_TL | Q_TR) | Q_TB | Q_BL | P_BL & Q_LR | Q_BR
        vpternlogd ymm6, ymm1, ymm8, 0xE0
        vpternlogd ymm6, ymm0, ymm3, 0xFE
        vpternlogd ymm6, ymm10, ymm13, 0xF8
        .if \chk
        vmovdqa64 ymm11, ymm\ab
        .endif
        vpternlogd ymm\ab, ymm6, ymm9, 0xE0
        .if \chk
        vpternlogd ymm14, ymm11, ymm\ab, 0xF6
        .endif
        # keep_L = P_TL & (Q_TB | Q_TR) | Q_TL | Q_BL | P_BL & Q_BR | Q_LR
        vpternlogd ymm7, ymm0, ymm8, 0xE0
        vpternlogd ymm7, ymm1, ymm3, 0xFE
        vpternlogd ymm7, ymm9, ymm13, 0xF8
        .if \chk
        vmovdqa64 ymm11, ymm\al
        .endif
        vpternlogd ymm\al, ymm7, ymm10, 0xE0
        .if \chk
        vpternlogd ymm14, ymm11, ymm\al, 0xF6
        .endif
        # keep_R = P_TR & (Q_TB | Q_TL) | Q_TR | Q_BR | P_BR & Q_BL | Q_LR
        vpternlogd ymm12, ymm0, ymm1, 0xE0
        vpternlogd ymm12, ymm8, ymm9, 0xFE
        vpternlogd ymm12, ymm3, ymm15, 0xF8
        .if \chk
        vmovdqa64 ymm11, ymm\ar
        .endif
        vpternlogd ymm\ar, ymm12, ymm10, 0xE0
        .if \chk
        vpternlogd ymm14, ymm11, ymm\ar, 0xF6
        .endif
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
# -- from PAT, PAIRB[t] (which of the six door pairs it connects) and GM[t][a] (the
# doors a is connected to, itself included, or 0 if none)
        xor     ecx, ecx
1:      movzx   eax, word ptr [r14 + PAT + rcx*2]
        mov     edx, 0x08CE                     # bits 1, 2, 3, 6, 7, 11: T-B T-L T-R B-L B-R L-R
        pext    edx, eax, edx
        mov     [r14 + PAIRB + rcx], dl
        xor     edx, edx
3:      mov     edi, eax
        and     edi, 15                         # row a
        popcnt  r9d, edi
        cmp     r9d, 2
        jae     4f
        xor     edi, edi                        # a door connected to nothing
4:      lea     r9, [rdx + rcx*4]
        mov     [r14 + GM + r9], dil
        mov     r9, rdx
        shl     r9, 6
        add     r9, rcx
        mov     [r14 + GMT + r9], dil
        shr     eax, 4
        inc     edx
        cmp     edx, 4
        jb      3b
        inc     ecx
        cmp     rcx, [r14 + H_NT]
        jb      1b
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

# -- the six pair bitmaps, a row at a time: the row's room indices through PAIRB
# (vpermi2b, a 64-entry byte table in two ymm), then bit k of those bytes is the row's
# dword in bitmap k (vptestmb under the n-column mask, kmovd straight to memory)
        vmovdqu ymm10, [r14 + PAIRB]
        vmovdqu ymm11, [r14 + PAIRB + 32]
        vmovdqa ymm12, [rip + bytes01]
        vpaddb  ymm13, ymm12, ymm12             # 2
        vpaddb  ymm14, ymm13, ymm13             # 4
        vpaddb  ymm15, ymm14, ymm14             # 8
        vpaddb  ymm8, ymm15, ymm15              # 16
        vpaddb  ymm9, ymm8, ymm8                # 32
        mov     rdx, [r14 + H_SIDE]
        mov     eax, -1
        bzhi    eax, eax, edx
        kmovd   k7, eax                         # the n columns
        mov     rsi, r12
        xor     ecx, ecx                        # row
3:      vmovdqu ymm0, [rsi]
        vpermi2b ymm0, ymm10, ymm11
        vptestmb k1{k7}, ymm0, ymm12
        kmovd   [r14 + PL_TB + rcx*4], k1
        vptestmb k1{k7}, ymm0, ymm13
        kmovd   [r14 + PL_TL + rcx*4], k1
        vptestmb k1{k7}, ymm0, ymm14
        kmovd   [r14 + PL_TR + rcx*4], k1
        vptestmb k1{k7}, ymm0, ymm15
        kmovd   [r14 + PL_BL + rcx*4], k1
        vptestmb k1{k7}, ymm0, ymm8
        kmovd   [r14 + PL_BR + rcx*4], k1
        vptestmb k1{k7}, ymm0, ymm9
        kmovd   [r14 + PL_LR + rcx*4], k1
        add     rsi, rdx
        inc     ecx
        cmp     rcx, rdx
        jb      3b
# -- a door is alive if its room connects it to another door: the alive bitmaps go
# straight into ymm16-27 (AT, AB, AL, AR, three slices each) for the peeling
        vmovdqa ymm0, [r14 + PL_TB + 0*32]
        vmovdqa ymm1, [r14 + PL_TL + 0*32]
        vmovdqa ymm2, [r14 + PL_TR + 0*32]
        vmovdqa ymm3, [r14 + PL_BL + 0*32]
        vmovdqa ymm4, [r14 + PL_BR + 0*32]
        vmovdqa ymm5, [r14 + PL_LR + 0*32]
        vpord   ymm16, ymm0, ymm1
        vpord   ymm16, ymm16, ymm2
        vpord   ymm19, ymm0, ymm3
        vpord   ymm19, ymm19, ymm4
        vpord   ymm22, ymm1, ymm3
        vpord   ymm22, ymm22, ymm5
        vpord   ymm25, ymm2, ymm4
        vpord   ymm25, ymm25, ymm5
        vmovdqa ymm0, [r14 + PL_TB + 1*32]
        vmovdqa ymm1, [r14 + PL_TL + 1*32]
        vmovdqa ymm2, [r14 + PL_TR + 1*32]
        vmovdqa ymm3, [r14 + PL_BL + 1*32]
        vmovdqa ymm4, [r14 + PL_BR + 1*32]
        vmovdqa ymm5, [r14 + PL_LR + 1*32]
        vpord   ymm17, ymm0, ymm1
        vpord   ymm17, ymm17, ymm2
        vpord   ymm20, ymm0, ymm3
        vpord   ymm20, ymm20, ymm4
        vpord   ymm23, ymm1, ymm3
        vpord   ymm23, ymm23, ymm5
        vpord   ymm26, ymm2, ymm4
        vpord   ymm26, ymm26, ymm5
        vmovdqa ymm0, [r14 + PL_TB + 2*32]
        vmovdqa ymm1, [r14 + PL_TL + 2*32]
        vmovdqa ymm2, [r14 + PL_TR + 2*32]
        vmovdqa ymm3, [r14 + PL_BL + 2*32]
        vmovdqa ymm4, [r14 + PL_BR + 2*32]
        vmovdqa ymm5, [r14 + PL_LR + 2*32]
        vpord   ymm18, ymm0, ymm1
        vpord   ymm18, ymm18, ymm2
        vpord   ymm21, ymm0, ymm3
        vpord   ymm21, ymm21, ymm4
        vpord   ymm24, ymm1, ymm3
        vpord   ymm24, ymm24, ymm5
        vpord   ymm27, ymm2, ymm4
        vpord   ymm27, ymm27, ymm5

# -- peel the dead ends: a door stays alive while its group has two doors on alive
# junctions.  ymm14 collects the bits removed in a round; stop when there are none.
        vpxord  ymm28, ymm28, ymm28
        vpbroadcastd ymm29, [r14 + CP_COL0]     # bit 0 in every row
        vpbroadcastd ymm30, [r14 + CP_COLLAST]  # bit n-1
.Lpeel:
        PEEL_SLICE 0, 16, 19, 22, 25, 28, 17, 0   # two rounds per test: the extra round
        PEEL_SLICE 1, 17, 20, 23, 26, 19, 18, 0   # at the fixpoint changes nothing
        PEEL_SLICE 2, 18, 21, 24, 27, 20, 28, 0
        vpxor   ymm14, ymm14, ymm14
        PEEL_SLICE 0, 16, 19, 22, 25, 28, 17, 1
        PEEL_SLICE 1, 17, 20, 23, 26, 19, 18, 1
        PEEL_SLICE 2, 18, 21, 24, 27, 20, 28, 1
        vptest  ymm14, ymm14
        jnz     .Lpeel
# -- an outer-wall door still alive is one that reaches another outer-wall door
        vpxor   ymm0, ymm0, ymm0
        vpternlogd ymm0, ymm16, [r14 + CP_WT + 0*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm19, [r14 + CP_WB + 0*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm22, [r14 + CP_WL + 0*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm25, [r14 + CP_WR + 0*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm17, [r14 + CP_WT + 1*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm20, [r14 + CP_WB + 1*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm23, [r14 + CP_WL + 1*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm26, [r14 + CP_WR + 1*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm18, [r14 + CP_WT + 2*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm21, [r14 + CP_WB + 2*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm24, [r14 + CP_WL + 2*32], 0xF8   # A | B & C
        vpternlogd ymm0, ymm27, [r14 + CP_WR + 2*32], 0xF8   # A | B & C
        vptest  ymm0, ymm0
        jnz     .Lbt_err5
        vmovdqa64 [r14 + PL_AT + 0*32], ymm16
        vmovdqa64 [r14 + PL_AB + 0*32], ymm19
        vmovdqa64 [r14 + PL_AL + 0*32], ymm22
        vmovdqa64 [r14 + PL_AR + 0*32], ymm25
        vmovdqa64 [r14 + PL_AT + 1*32], ymm17
        vmovdqa64 [r14 + PL_AB + 1*32], ymm20
        vmovdqa64 [r14 + PL_AL + 1*32], ymm23
        vmovdqa64 [r14 + PL_AR + 1*32], ymm26
        vmovdqa64 [r14 + PL_AT + 2*32], ymm18
        vmovdqa64 [r14 + PL_AB + 2*32], ymm21
        vmovdqa64 [r14 + PL_AL + 2*32], ymm24
        vmovdqa64 [r14 + PL_AR + 2*32], ymm27

# -- the alive doors per cell as a byte: each bitmap row as a mask, merged into the
# row's bytes with a masked vpaddb of its door bit.  Then EXITS, per (cell, door): the
# cell's room's group of that door (GMT through vpermi2b), AND alive, minus the door
# itself, one vpternlogd; the four door vectors interleaved to (cell, door) order by
# two vpermi2b over [e0|e1] and [e2|e3].  FIRSTF is EXITS through FTAB (vpshufb).
        vmovdqa ymm8, [rip + bytes01]
        vpaddb  ymm9, ymm8, ymm8                # 2
        vpaddb  ymm10, ymm9, ymm9               # 4
        vpaddb  ymm11, ymm10, ymm10             # 8
        vmovdqu64 ymm16, [r14 + GMT]
        vmovdqu64 ymm17, [r14 + GMT + 32]
        vmovdqu64 ymm18, [r14 + GMT + 64]
        vmovdqu64 ymm19, [r14 + GMT + 96]
        vmovdqu64 ymm20, [r14 + GMT + 128]
        vmovdqu64 ymm21, [r14 + GMT + 160]
        vmovdqu64 ymm22, [r14 + GMT + 192]
        vmovdqu64 ymm23, [r14 + GMT + 224]
        vmovdqa64 zmm24, [rip + ilv_lo]
        vmovdqa64 zmm25, [rip + ilv_hi]
        vbroadcasti32x4 zmm26, [r14 + FTAB]
        vpxord  zmm31, zmm31, zmm31
        lea     rdi, [r14 + ALIVE]
        lea     r8, [r14 + EXITS]
        mov     rsi, r12
        mov     rdx, [r14 + H_SIDE]
        xor     ecx, ecx
7:      kmovd   k1, [r14 + PL_AT + rcx*4]
        kmovd   k2, [r14 + PL_AB + rcx*4]
        kmovd   k3, [r14 + PL_AL + rcx*4]
        kmovd   k4, [r14 + PL_AR + rcx*4]
        kord    k5, k1, k2
        kord    k6, k3, k4
        kortestd k5, k6
        jz      8f                              # nothing alive in the row: zeros
        vmovdqu8 ymm0{k1}{z}, ymm8
        vpaddb  ymm0{k2}, ymm0, ymm9
        vpaddb  ymm0{k3}, ymm0, ymm10
        vpaddb  ymm0{k4}, ymm0, ymm11
        vmovdqu [rdi], ymm0
        vmovdqu ymm1, [rsi]                     # the row's room types
        vmovdqa ymm2, ymm1
        vpermi2b ymm2, ymm16, ymm17             # door T's group
        vpternlogd ymm2, ymm0, [rip + not_t]{1to8}, 0x80
        vmovdqa ymm3, ymm1
        vpermi2b ymm3, ymm18, ymm19
        vpternlogd ymm3, ymm0, [rip + not_b]{1to8}, 0x80
        vmovdqa ymm4, ymm1
        vpermi2b ymm4, ymm20, ymm21
        vpternlogd ymm4, ymm0, [rip + not_l]{1to8}, 0x80
        vmovdqa ymm5, ymm1
        vpermi2b ymm5, ymm22, ymm23
        vpternlogd ymm5, ymm0, [rip + not_r]{1to8}, 0x80
        vinserti64x4 zmm2, zmm2, ymm3, 1
        vinserti64x4 zmm4, zmm4, ymm5, 1
        vmovdqa64 zmm6, zmm24
        vpermi2b zmm6, zmm2, zmm4               # cells 0..15, four doors each
        vmovdqa64 zmm7, zmm25
        vpermi2b zmm7, zmm2, zmm4               # cells 16..31
        vmovdqu64 [r8], zmm6
        vmovdqu64 [r8 + 64], zmm7
        vpshufb zmm6, zmm26, zmm6
        vpshufb zmm7, zmm26, zmm7
        vmovdqu64 [r8 + FIRSTF - EXITS], zmm6
        vmovdqu64 [r8 + FIRSTF - EXITS + 64], zmm7
9:      add     rdi, rdx
        add     rsi, rdx
        lea     r8, [r8 + rdx*4]
        inc     ecx
        cmp     rcx, rdx
        jb      7b
        jmp     .Lbt_search
8:      vmovdqu64 [rdi], ymm31                   # (a dead cell's FIRSTF is never read)
        vmovdqu64 [r8], zmm31
        vmovdqu64 [r8 + 64], zmm31
        jmp     9b
.Lbt_search:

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

# -- the level program, from ROUTES and the pool: per routed (type, pair) the record,
# then the crossings as byte offsets (x8), padded to a multiple of four with offset 0,
# a diagonal entry of room type 0, always 0.  A pair with no route goes on the fill
# list instead: both buffers still hold whatever it was before the routes changed, so
# the next two levels store infinity there.
        lea     rdi, [r14 + PROG + PROG_REC]
        lea     r11, [r14 + PROG]               # the fill list
        lea     r8, [r14 + ROUTES]
        xor     r15d, r15d                      # type*128
        mov     rbx, [r14 + H_NT]
        shl     rbx, 7
        lea     r10, [rip + pair_off]
.Lpg_type:
        xor     ecx, ecx                        # pair
.Lpg_pair:
        mov     edx, [r8 + R_CNT]
        mov     rax, [r8 + R_CONST]
        mov     esi, [r8 + R_OFF]
        test    edx, edx
        jz      3f
        lea     ebp, [rdx + 3]
        shr     ebp, 2
        mov     [rdi], bp
        movzx   eax, byte ptr [r10 + rcx*2]
        add     eax, r15d
        mov     [rdi + 2], ax
        movzx   eax, byte ptr [r10 + rcx*2 + 1]
        add     eax, r15d
        mov     [rdi + 4], ax
        mov     rax, [r8 + R_CONST]
        mov     [rdi + 8], rax
        add     rdi, 16
        lea     rsi, [r14 + RPOOL + rsi*2]
        xor     r9d, r9d
1:      cmp     r9d, edx
        jae     2f
        vmovdqu ymm0, [rsi + r9*2]
        vpsllw  ymm0, ymm0, 3
        vmovdqu [rdi + r9*2], ymm0
        add     r9d, 16
        jmp     1b
2:      mov     qword ptr [rdi + rdx*2], 0      # the padding
        lea     rdi, [rdi + rbp*8]
        jmp     4f
3:      movzx   eax, byte ptr [r10 + rcx*2]     # no route: fill both entries
        add     eax, r15d
        mov     [r11], ax
        movzx   eax, byte ptr [r10 + rcx*2 + 1]
        add     eax, r15d
        mov     [r11 + 2], ax
        add     r11, 4
4:      add     r8, 16
        inc     ecx
        cmp     ecx, 6
        jb      .Lpg_pair
        sub     r15d, -128
        cmp     r15, rbx
        jb      .Lpg_type
        mov     [r14 + H_PEND], rdi
        lea     rax, [r14 + PROG]
        sub     r11, rax
        shr     r11, 1
        mov     [r14 + H_FILLN], r11
        mov     qword ptr [r14 + H_FILLLV], 2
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


# try_source: a depth-first search over the alive junctions from middle door edi
# (index esi, the root), unless it is dead or already reached, then the routes
# between the middle doors of its component.  eax = 0 or an error.
# The search keeps its path from the root in PATH, one crossing (type*16 + in*4 +
# out, a DA/DB index) per cell, and the open cells' remaining exits on a stack.  An
# exit through a junction seen before can only mean a cycle.  An exit onto the outer
# wall is a middle door t (the peeling left no other): PATH is then the route from the
# root to t and is copied into the pool.  The route between two other middle doors
# t1, t2 is read off their two routes from the root: they agree up to some cell, which
# both enter by the same door and leave by different ones (b1, b2); that cell becomes
# one crossing b1 -> b2 and the two tails follow it.
try_source:
        movzx   eax, word ptr [r14 + VIS + rdi*2]
        cmp     rax, [r14 + H_SBASE]
        ja      .Lts_ok                         # part of a component already searched
        movzx   r11d, word ptr [r14 + H_TINC + rsi*2]   # its single (cell, door)
        mov     ecx, r11d
        shr     ecx, 2
        mov     edx, r11d
        and     edx, 3
        movzx   eax, byte ptr [r14 + ALIVE + rcx]
        bt      eax, edx
        jnc     .Lts_ok                         # the door leads nowhere
        mov     [r14 + TROOT], esi
        mov     dword ptr [r14 + TROUTE + 4], 0 # no routes from the root yet
        mov     dword ptr [r14 + TROUTE + 12], 0
        mov     dword ptr [r14 + TROUTE + 20], 0
        mov     dword ptr [r14 + TROUTE + 28], 0
        mov     ebx, [r14 + H_STAMP]
        inc     ebx
        mov     [r14 + H_STAMP], ebx            # this search's stamp
        mov     [r14 + VIS + rdi*2], bx
        lea     r8, [r14 + QUEUE]
        xor     r10d, r10d                      # depth of the current cell on the path
        xor     r13d, r13d                      # open cells on the stack
# Along a corridor the next (cell, door) is this cell*4 + FIRSTF: one load and an add
# per cell on the dependency chain.  The junction itself comes from CJN off the chain.
.Ldfs_enter:                                    # r11d: the (cell, door) to enter by
        movsx   ebp, byte ptr [r14 + FIRSTF + r11]      # the first exit's far side - cell*4
        movzx   eax, byte ptr [r14 + EXITS + r11]       # the alive doors it leads on to
        mov     ecx, r11d
        shr     ecx, 2                          # the cell
        mov     r9d, r11d
        and     r9d, -4                         # cell*4
        and     r11d, 3                         # the door we came in by
        movzx   edx, byte ptr [r12 + rcx]       # its room type
        shl     edx, 4
        lea     edx, [rdx + r11*4]              # type*16 + in*4: the crossing, minus the exit
        lea     r11d, [rbp + r9]                # where the first exit leads
        tzcnt   esi, eax                        # exit door b
        jc      .Ldfs_up                        # no exit at all
        blsr    eax, eax
        lea     ebp, [rsi + r9]
        mov     ecx, [r14 + CJN + rbp*4]        # junction y (its far side is r11d)
        movzx   ebp, cx
        cmp     ecx, NONE << 16
        jb      .Ldfs_take
        mov     r11d, NONE                      # unless it is on the outer wall
        jmp     .Ldfs_take
.Ldfs_exit:
        test    eax, eax
        jz      .Ldfs_up
        tzcnt   esi, eax                        # exit door b
        blsr    eax, eax
        lea     ebp, [rsi + r9]
        mov     r11d, [r14 + CJN + rbp*4]       # junction y, and its far side
        movzx   ebp, r11w
        shr     r11d, 16
.Ldfs_take:                                     # ebp junction y, r11d its far side
        cmp     [r14 + VIS + rbp*2], bx
        je      .Lts_cycle                      # seen before: a cycle
        mov     [r14 + VIS + rbp*2], bx
        add     esi, edx
        mov     [r14 + PATH + r10*2], si        # the crossing on the path
        cmp     r11d, NONE
        je      .Ldfs_door                      # the outer wall: a middle door
        test    eax, eax
        jz      1f
        mov     [r8 + r13*8], al                # a branch: this cell stays open
        mov     [r8 + r13*8 + 2], dx
        mov     [r8 + r13*8 + 4], r9w
        mov     [r8 + r13*8 + 6], r10w
        inc     r13d
1:      inc     r10d
        jmp     .Ldfs_enter
.Ldfs_up:
        test    r13d, r13d
        jz      .Ldfs_done
        dec     r13d
        movzx   eax, byte ptr [r8 + r13*8]
        movzx   edx, word ptr [r8 + r13*8 + 2]
        movzx   r9d, word ptr [r8 + r13*8 + 4]
        movzx   r10d, word ptr [r8 + r13*8 + 6]
        jmp     .Ldfs_exit
.Ldfs_door:                                     # junction ebp is a middle door: which?
        xor     ecx, ecx
1:      cmp     bp, [r14 + H_TERM + rcx*2]
        je      2f
        inc     ecx
        cmp     ecx, 4
        jb      1b
        jmp     .Lts_cycle                      # cannot happen after the wall check
2:      mov     rdi, [r14 + H_RP]               # copy PATH[0..depth] into the pool
        lea     esi, [r10 + 1]                  # crossings
        lea     r11, [rdi + rsi]
        cmp     r11, RPOOL_CAP
        jae     .Lts_full
        mov     [r14 + H_RP], r11
        mov     [r14 + TROUTE + rcx*8], edi
        mov     [r14 + TROUTE + rcx*8 + 4], esi
        lea     r11, [r14 + RPOOL + rdi*2]
        xor     ebp, ebp
3:      vmovdqu ymm0, [r14 + PATH + rbp*2]      # 16 at a time; the excess is overwritten later
        vmovdqu [r11 + rbp*2], ymm0
        add     ebp, 16
        cmp     ebp, esi
        jb      3b
        mov     ebp, [r14 + TROOT]              # the route root -> door ecx (root < ecx)
        lea     ebp, [rcx + rbp*4]
        lea     r11, [rip + pair_index]
        movzx   ebp, byte ptr [r11 + rbp]
        shl     ebp, 4
        imul    r11d, r15d, 96
        add     ebp, r11d
        mov     [r14 + ROUTES + rbp + R_OFF], edi
        mov     [r14 + ROUTES + rbp + R_CNT], esi
        dec     esi
        mov     [r14 + ROUTES + rbp + R_CONST], rsi     # one step per junction between crossings
        jmp     .Ldfs_exit

.Ldfs_done:                                     # routes between two non-root middle doors
        mov     ecx, [r14 + TROOT]
        inc     ecx                             # t1
.Lts_t1:
        cmp     ecx, 3
        jae     .Lts_ok
        cmp     dword ptr [r14 + TROUTE + rcx*8 + 4], 0
        je      .Lts_t1next
        lea     edx, [rcx + 1]                  # t2
.Lts_t2:
        cmp     dword ptr [r14 + TROUTE + rdx*8 + 4], 0
        je      .Lts_t2next
        mov     esi, [r14 + TROUTE + rcx*8]
        lea     rsi, [r14 + RPOOL + rsi*2]      # route root -> t1
        mov     edi, [r14 + TROUTE + rdx*8]
        lea     rdi, [r14 + RPOOL + rdi*2]      # route root -> t2
        mov     r8d, [r14 + TROUTE + rcx*8 + 4]
        mov     r9d, [r14 + TROUTE + rdx*8 + 4]
        xor     ebp, ebp                        # the first crossing where they differ
4:      vmovdqu ymm0, [rsi + rbp*2]
        vpcmpneqw k1, ymm0, [rdi + rbp*2]
        kmovd   eax, k1
        test    eax, eax
        jnz     5f
        add     ebp, 16
        jmp     4b
5:      tzcnt   eax, eax
        add     ebp, eax
        cmp     ebp, r8d
        jae     .Lts_cycle                      # one route a prefix of the other: impossible in a tree
        cmp     ebp, r9d
        jae     .Lts_cycle
        sub     r8d, ebp                        # tail lengths, the shared cell included
        sub     r9d, ebp
        lea     rsi, [rsi + rbp*2]
        lea     rdi, [rdi + rbp*2]
        mov     r10, [r14 + H_RP]
        lea     r11, [r10 + r8]
        add     r11, r9
        dec     r11
        cmp     r11, RPOOL_CAP
        jae     .Lts_full
        mov     [r14 + H_RP], r11
        lea     r11, [r14 + RPOOL + r10*2]      # the new route
        movzx   eax, word ptr [rsi]             # type*16 + a*4 + b1
        movzx   ebp, word ptr [rdi]             # type*16 + a*4 + b2
        and     ebp, 3
        push    rbx
        mov     ebx, eax
        and     ebx, 3
        and     eax, -16
        lea     eax, [rax + rbx*4]
        add     eax, ebp
        pop     rbx
        mov     [r11], ax                       # the shared cell, crossed b1 -> b2
        add     r11, 2
        mov     ebp, 1                          # t1's tail
6:      cmp     ebp, r8d
        jae     7f
        vmovdqu ymm0, [rsi + rbp*2]
        vmovdqu [r11 + rbp*2 - 2], ymm0
        add     ebp, 16
        jmp     6b
7:      lea     r11, [r11 + r8*2 - 2]
        mov     ebp, 1                          # t2's tail
8:      cmp     ebp, r9d
        jae     9f
        vmovdqu ymm0, [rdi + rbp*2]
        vmovdqu [r11 + rbp*2 - 2], ymm0
        add     ebp, 16
        jmp     8b
9:      lea     r11d, [rdx + rcx*4]             # the pair's ROUTES entry
        lea     rax, [rip + pair_index]
        movzx   r11d, byte ptr [rax + r11]
        shl     r11d, 4
        imul    eax, r15d, 96
        add     r11d, eax
        mov     [r14 + ROUTES + r11 + R_OFF], r10d
        lea     eax, [r8 + r9 - 1]
        mov     [r14 + ROUTES + r11 + R_CNT], eax
        dec     eax
        mov     [r14 + ROUTES + r11 + R_CONST], rax
.Lts_t2next:
        inc     edx
        cmp     edx, 4
        jb      .Lts_t2
.Lts_t1next:
        inc     ecx
        jmp     .Lts_t1
.Lts_ok:
        xor     eax, eax
        ret
.Lts_cycle:
        mov     eax, 6
        ret
.Lts_full:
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
inf4:       .quad   INF, INF, INF, INF
bytes01:    .fill   32, 1, 1
        .balign 64
ilv_lo:     .byte   0, 32, 64, 96, 1, 33, 65, 97, 2, 34, 66, 98, 3, 35, 67, 99, 4, 36, 68, 100, 5, 37, 69, 101, 6, 38, 70, 102, 7, 39, 71, 103, 8, 40, 72, 104, 9, 41, 73, 105, 10, 42, 74, 106, 11, 43, 75, 107, 12, 44, 76, 108, 13, 45, 77, 109, 14, 46, 78, 110, 15, 47, 79, 111
ilv_hi:     .byte   16, 48, 80, 112, 17, 49, 81, 113, 18, 50, 82, 114, 19, 51, 83, 115, 20, 52, 84, 116, 21, 53, 85, 117, 22, 54, 86, 118, 23, 55, 87, 119, 24, 56, 88, 120, 25, 57, 89, 121, 26, 58, 90, 122, 27, 59, 91, 123, 28, 60, 92, 124, 29, 61, 93, 125, 30, 62, 94, 126, 31, 63, 95, 127
not_t:      .long   0xFEFEFEFE                  # every door bit but the entry door's
not_b:      .long   0xFDFDFDFD
not_l:      .long   0xFBFBFBFB
not_r:      .long   0xF7F7F7F7
        .balign 64
cj_cell:    .long   0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3
cj_far:     .long   1, 0, -1, 6,  1, 0, -1, 6,  1, 0, -1, 6,  1, 0, -1, 6   # 4n is added below
one32:      .long   1
rowpos:     .byte   0, 32, 64, 4, 36, 68, 8, 40, 72, 12, 44, 76, 16, 48, 80, 20, 52, 84, 24, 56, 88, 28, 60, 92   # row r -> byte offset in the level-0 layout
pair_off:   .byte   1*8, 4*8,  2*8, 8*8,  3*8, 12*8,  6*8, 9*8,  7*8, 13*8,  11*8, 14*8   # [a][b], [b][a]
pair_index: .byte   0, 0, 1, 2,  0, 0, 3, 4,  0, 0, 0, 5,  0, 0, 0, 0   # [a*4 + b], a < b
ch_dot:     .byte   '.'
ch_hash:    .byte   '#'

        .section .note.GNU-stack,"",@progbits
