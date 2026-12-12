# day10.S -- AoC 2026 day 10 "Factory Shelters", x86-64 AVX2 + BMI2, no libc.
#
# Exports the aoc.h contract: day10_load / day10_solve / day10_free.
#
# The input is a list of mazes separated by blank lines.  Every '@' robot sits in its own
# walled chamber with one 'S' shelter.  Part 1 multiplies, over the mazes, the sum of the
# robots' shortest paths to their shelters.  Part 2 broadcasts one instruction stream to
# all robots of a maze (a robot facing a wall stays put) and asks for the shortest stream
# that has every robot on its shelter at the same time; the answer is again the product.
#
# Every chamber is flooded once from its shelter (BFS): cells, moves, each cell's distance
# to the shelter with the parent and letter toward it, and the robot's cell.
#
# Part 2 is A* over the joint state (one cell per distinct chamber, packed B bits each
# into a qword) with a bucket queue on f = g + h (sub-buckets by h, the deepest node
# first) and an open-addressing hash of best g; with three or more chambers one node is
# kept in reserve per expansion so two expansions overlap.  The heuristic is the max of
#   * each robot's own distance to its shelter,
#   * for every pair of chambers the exact joint distance of the pair ("pair table"):
#       small chambers (<= 32 cells)  exact table over cell x cell, u8, built by a SIMD
#                                     sweep (each layer gathers the successor rows with
#                                     vpshufb and marks the unreached states hit by it;
#                                     only rows with a changed successor row are swept)
#       large chambers (trees)        the chamber is collapsed onto the start-shelter path:
#                                     cell -> (position of its attach point, distance to
#                                     it); a position may park for free when the path cell
#                                     is blocked or has a side branch.  Two walkers on a
#                                     path never swap order under a common stream, so the
#                                     joint distance is monotone in each position and is
#                                     computed exactly by a DP over the anti-diagonals
#                                     pa + pb (see merged_table): 16 cells per step from
#                                     the two diagonals above, then a distance transform
#                                     along the sideways edges of the diagonal, vectorised
#                                     inside each 16-cell chunk with scalar runs across the
#                                     chunk borders.  u16 table; h adds min(distance to
#                                     attach point) of the pair.
#   Small tables stop at the layer that reaches the start; unreached states then count as
#   one layer more (still a lower bound).  With many small chambers only the MAXPAIRS
#   pairs whose paths have the longest common supersequence get a table.  All of this is
#   consistent, so f never decreases.
#
# Handle layout: one anonymous mmap, page aligned, zero filled.  Offsets below.
# Error codes from solve: 1 grid too wide/tall, ragged, or too many robots/mazes
#   2 chamber too large / no shelter / path too long   3 chambers x bits > 64
#   4 table pool exhausted   5 a large chamber is not a tree   6 queue/bucket overflow
#   7 no solution

        .set    H_MAPLEN,   0
        .set    H_N,        8
        .set    H_TEXT,     16
        .set    H_GEN,      24
        .set    H_NPAIRS,   28
        .set    H_NCH,      32
        .set    H_NROB,     36
        .set    H_BITS,     40
        .set    H_MODE,     44              # 1 = merged (path-collapsed) tables
        .set    H_BMASK,    48
        .set    H_POOLUSED, 56
        .set    H_GRID,     64              # current grid: text address
        .set    H_STRIDE,   72              # W + 1
        .set    H_W,        80
        .set    H_H,        84
        .set    H_HEURFN,   88              # heuristic routine for this grid (heur / heur2m / heur3m)
        .set    H_RESV,     96              # astar keeps a node in reserve (3+ chambers)
        .set    H_CP,       0x4300          # 16 qwords: distinct chamber records
        .set    H_PAIRS,    0x4400          # 120 x 16 pair descriptors
        .set    P_TAB,      0               # table pointer
        .set    P_STRIDE,   8               # word: table row stride (exact: 32; merged: RS words);
                                            # reused as the selection score while ranking pairs
        .set    P_I,        10
        .set    P_J,        11
        .set    P_KMAX,     12
        .set    MAXPAIRS,   16              # exact mode keeps the most constraining pairs
        .set    H_DBG,      0x9000          # PROFILE: 16 qwords of cycle counts, [0x9080] last tsc
        .set    H_CID,      0x10000         # 128 x 256 bytes chamber id per cell (0xff none)
        .set    H_CIDX,     0x18000         # 128 x 256 u16 cell index within chamber
        .set    H_Q,        0x28000         # 2048 u16 BFS queue (+ slack: pushes are unconditional)
        .set    H_PAR,      0x29100         # 2048 u16 parent
        .set    H_PD,       0x2A100         # 2048 bytes letter to parent
        .set    H_CH,       0x30000         # 16 chamber records of CH_SIZE
        .set    H_TRQ,      0xD0000         # 16 x 2048 x 32 B: successor rows, pre-shifted (astar)
        .set    H_PK,       0x1D0000        # 16 x 2048 qwords: distance | pos << 16 | off << 32
        .set    H_HTAB,     0x210000        # 65536 x 16: state qword, gen<<16 | g dword, pad
        .set    H_ARENA,    0x310000        # 65536 x 16 nodes
        .set    H_FMASK,    0x410000        # MAXF x 128 bits: occupied sub-buckets of each f
        .set    H_HEAD2,    0x420000        # MAXF x 128 dwords: list heads per (f, min(h, 127))
        .set    H_POOL,     0x620000        # 4 MiB of tables
        .set    POOL_SIZE,  0x400000
        .set    H_SPAD,     0xA20000        # 1 KB: A's path letters with sentinels (merged_table)
        .set    H_TPAD,     0xA20400        # 1 KB: B's path letters reversed, with sentinels
        .set    H_EDGE,     0xA20800        # 8 qwords: sideways edge bits of one diagonal
        .set    H_HX,       0xA20C00        # exact-mode heuristic constants (heur_ex):
        .set    HX_I,       0               #   16 bytes: chamber i of pair p (vpshufb control)
        .set    HX_J,       16              #   16 bytes: chamber j
        .set    HX_PB,      32              #   16 dwords: byte offset of pair p's table in the pool
        .set    HX_KM,      96              #   16 dwords: kmax + 1 of pair p
        .set    HX_DIST,    160             #   12 x 32 bytes: distance to the shelter per cell
        .set    H_FIXED,    0xA21000        # text follows

        .set    CH_SIZE,    0xA000
        .set    C_NCELL,    0
        .set    C_START,    4
        .set    C_GOAL,     8
        .set    C_PLEN,     12
        .set    C_TREE,     16
        .set    C_X0,       20
        .set    C_Y0,       24
        .set    C_ID,       28
        .set    C_EDGES,    32
        .set    C_TRANS,    0x100           # 2048 x 4 u16: letter -> cell (self if blocked)
        .set    C_CELLPOS,  0x4100          # 2048 u16: x*256+y
        .set    C_DIST,     0x5100          # 2048 u16: distance to shelter
        .set    C_POS,      0x6100          # 2048 u16: attach position on the path
        .set    C_OFF,      0x7100          # 2048 u16: distance to the attach point
        .set    C_PATH,     0x8100          # 512 u16 cells of the path
        .set    C_SIGMA,    0x8500          # 512 bytes letters of the path
        .set    C_SHUF,     0x8F00          # 4 x 32 bytes: vpshufb index per letter (exact)
        .set    C_SEL,      0x9000          # 4 x 32 bytes: high-half select per letter
        .set    C_LMASK,    0x9100          # 4 qwords: bit p set iff sigma[p] == letter (exact mode)

        .set    MAXCELL,    2048
        .set    MAXPATH,    512
        .set    MAXCH,      16
        .set    MAXW,       256
        .set    MAXH,       128
        .set    MAXF,       4096
        .set    HBITS,      16
        .set    MAXNODES,   0xFFFF              # nodes per search (16-bit links)
        .set    HASHMUL,    0x9E3779B97F4A7C15
        .set    INF16,      0xFFFF
        .set    EMPTY,      0xFFFFFFFF

        .intel_syntax noprefix

# TICK n: (PROFILE builds only) add the cycles since the previous tick to counter n
        .macro  TICK n
#ifdef PROFILE
        push    rax
        push    rdx
        rdtsc
        shl     rdx, 32
        or      rax, rdx
        mov     rdx, [r15 + H_DBG + 0x80]
        mov     [r15 + H_DBG + 0x80], rax
        sub     rax, rdx
        add     [r15 + H_DBG + \n*8], rax
        pop     rdx
        pop     rax
#endif
        .endm

        .text

# ============================================================================ load
        .globl  day10_load
        .type   day10_load, @function
# void *day10_load(const char *path)
day10_load:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 144                        # struct stat

        mov     eax, 2                          # open(path, O_RDONLY)
        xor     esi, esi
        xor     edx, edx
        syscall
        test    rax, rax
        js      .Lfail
        mov     ebx, eax
        mov     eax, 5                          # fstat
        mov     edi, ebx
        mov     rsi, rsp
        syscall
        test    rax, rax
        js      .Lfail_close
        mov     r12, [rsp + 48]                 # st_size
        lea     r14, [r12 + H_FIXED + 64 + 4095]
        and     r14, -4096
        mov     eax, 9                          # mmap(0, len, RW, PRIVATE|ANON, -1, 0)
        xor     edi, edi
        mov     rsi, r14
        mov     edx, 3
        mov     r10d, 0x22
        mov     r8, -1
        xor     r9d, r9d
        syscall
        cmp     rax, -4095
        jae     .Lfail_close
        mov     r15, rax
        mov     [r15 + H_MAPLEN], r14
        lea     rax, [r15 + H_FIXED]
        mov     [r15 + H_TEXT], rax
        xor     r13d, r13d
.Lread:
        cmp     r13, r12
        jae     .Lread_done
        xor     eax, eax                        # read
        mov     edi, ebx
        lea     rsi, [r15 + H_FIXED + r13]
        mov     rdx, r12
        sub     rdx, r13
        syscall
        test    rax, rax
        jle     .Lread_done
        add     r13, rax
        jmp     .Lread
.Lread_done:
        mov     eax, 3                          # close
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
        .size   day10_load, .-day10_load


        .globl  day10_free
        .type   day10_free, @function
day10_free:
        test    rdi, rdi
        jz      1f
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap
        syscall
1:      ret
        .size   day10_free, .-day10_free


# ============================================================================ solve
# Stack frame of day10_solve (rbp based)
        .set    L_P1,       -8                  # part 1 product
        .set    L_P2,       -16
        .set    L_OUT1,     -24                 # int64_t *part1
        .set    L_OUT2,     -32
        .set    L_CUR,      -40                 # text cursor
        .set    L_END,      -48
        .set    L_SUM,      -56                 # part 1 sum of the grid
        .set    L_QH,       -64                 # BFS queue head (helpers)
        .set    L_T0,       -72                 # helper scratch
        .set    L_T1,       -80
        .set    L_T2,       -88
        .set    L_T3,       -96
        .set    L_POS,      -160                # 16 dwords: attach positions (heur)
        .set    L_OFF,      -224                # 16 dwords
        .set    L_SUCC,     -256                # 4 qwords: successor states
        .set    L_SLOT,     -272                # 4 dwords: their hash slots
        .set    L_RBX,      -280                # saved caller registers
        .set    L_R12,      -288
        .set    L_R13,      -296
        .set    L_R14,      -304
        .set    L_R15,      -312
        .set    L_GOAL,     -320                # packed goal state (astar)
        .set    L_EXP,      -328                # (PROFILE) state being expanded
        .set    L_B,        -336                # astar: reserved node (0 = none)
        .set    FRAME,      352

        .globl  day10_solve
        .type   day10_solve, @function
# int day10_solve(void *h, int64_t *part1, int64_t *part2)
day10_solve:
        push    rbp
        mov     rbp, rsp
        sub     rsp, FRAME
        mov     [rbp + L_RBX], rbx
        mov     [rbp + L_R12], r12
        mov     [rbp + L_R13], r13
        mov     [rbp + L_R14], r14
        mov     [rbp + L_R15], r15
        mov     r15, rdi
        mov     [rbp + L_OUT1], rsi
        mov     [rbp + L_OUT2], rdx
        mov     qword ptr [rbp + L_P1], 1
        mov     qword ptr [rbp + L_P2], 1
        mov     rax, [r15 + H_TEXT]
        mov     [rbp + L_CUR], rax
        add     rax, [r15 + H_N]
        mov     [rbp + L_END], rax
        mov     byte ptr [rax], 0               # terminator (slack after the text)
        TICK    0

# ---- next grid
.Lgrid:
        mov     rsi, [rbp + L_CUR]
        mov     rdx, [rbp + L_END]
1:      cmp     rsi, rdx
        jae     .Lsolve_done
        cmp     byte ptr [rsi], '\n'
        jne     2f
        inc     rsi
        jmp     1b
2:      mov     r14, rsi                        # grid base
        xor     ecx, ecx                        # W
3:      movzx   eax, byte ptr [rsi + rcx]
        cmp     al, '\n'
        je      4f
        test    al, al
        jz      4f
        inc     ecx
        jmp     3b
4:      cmp     ecx, MAXW
        ja      .Lerr1
        mov     [r15 + H_W], ecx
        lea     r13d, [rcx + 1]
        mov     [r15 + H_STRIDE], r13           # stride (r13 zero extended by lea)
        xor     edi, edi                        # H
5:      cmp     rsi, rdx                        # count rows of width W
        jae     6f
        xor     eax, eax
51:     movzx   r8d, byte ptr [rsi + rax]
        cmp     r8b, '\n'
        je      52f
        test    r8b, r8b
        jz      52f
        inc     eax
        jmp     51b
52:     test    eax, eax
        jz      6f                              # blank line ends the grid
        cmp     eax, ecx
        jne     .Lerr1
        inc     edi
        lea     rsi, [rsi + rax + 1]
        jmp     5b
6:      cmp     edi, MAXH
        ja      .Lerr1
        mov     [r15 + H_H], edi
        mov     [r15 + H_GRID], r14
        mov     [rbp + L_CUR], rsi

        TICK    1                               # parse
# ---- chamber id map: 0xFF = unvisited open cell, 0xFE = wall ('#'), else chamber id
        vpcmpeqb ymm1, ymm1, ymm1               # all ones
        mov     eax, '#'
        vmovd   xmm2, eax
        vpbroadcastb ymm2, xmm2
        xor     ecx, ecx                        # x
1:      mov     rax, rcx
        imul    rax, r13
        lea     rsi, [r14 + rax]                # text row
        mov     rdi, rcx
        shl     rdi, 8
        lea     rdi, [r15 + H_CID + rdi]        # map row
        xor     edx, edx
2:      vmovdqu ymm0, [rsi + rdx]
        vpcmpeqb ymm0, ymm0, ymm2               # 0xFF where '#'
        vpaddb  ymm0, ymm0, ymm1                # wall -> 0xFE, open -> 0xFF
        vmovdqu [rdi + rdx], ymm0
        add     edx, 32
        cmp     edx, [r15 + H_W]
        jb      2b
        inc     ecx
        cmp     ecx, [r15 + H_H]
        jb      1b

# ---- flood every shelter's chamber (and find its robot)
        mov     dword ptr [r15 + H_NROB], 0
        xor     r12d, r12d                      # x
.Lrow:
        cmp     r12d, [r15 + H_H]
        jae     .Lrobots_done
        mov     rax, r12
        imul    rax, r13
        lea     r9, [r14 + rax]                 # row address
        xor     ebx, ebx                        # y
.Lcol:
        cmp     ebx, [r15 + H_W]
        jae     .Lrow_next
        cmp     byte ptr [r9 + rbx], 'S'
        jne     .Lcol_next
        mov     edx, [r15 + H_NROB]
        cmp     edx, MAXCH
        jae     .Lerr1
        inc     dword ptr [r15 + H_NROB]
        mov     rdi, rdx
        imul    rdi, rdi, CH_SIZE
        add     rdi, r15
        add     rdi, H_CH                       # record
        mov     [rdi + C_ID], edx
        mov     esi, r12d
        shl     esi, 8
        or      esi, ebx                        # cpos
        mov     [rbp + L_T0], r9
        mov     [rbp + L_T1], r12
        mov     [rbp + L_T2], rbx
        call    flood
        test    eax, eax
        jnz     .Lerr_code
        cmp     dword ptr [rbx + C_START], 0
        jl      .Lno_robot                      # a shelter without a robot: drop the record
        call    pathinfo                        # rbx = record; needs the flood's BFS data
        test    eax, eax
        jnz     .Lerr_code
        jmp     .Lrobot_done
.Lno_robot:
        dec     dword ptr [r15 + H_NROB]
.Lrobot_done:
        mov     r9, [rbp + L_T0]
        mov     r12, [rbp + L_T1]
        mov     rbx, [rbp + L_T2]
.Lcol_next:
        inc     ebx
        jmp     .Lcol
.Lrow_next:
        inc     r12d
        jmp     .Lrow
.Lrobots_done:
        mov     ecx, [r15 + H_NROB]
        test    ecx, ecx
        jz      .Lerr1

        TICK    2                               # flood
# ---- part 1: sum of the robots' own distances
        xor     eax, eax
        lea     rdi, [r15 + H_CH]
        xor     edx, edx
1:      mov     esi, [rdi + C_START]
        movzx   esi, word ptr [rdi + C_DIST + rsi*2]
        add     rax, rsi
        add     rdi, CH_SIZE
        inc     edx
        cmp     edx, ecx
        jb      1b
        imul    rax, [rbp + L_P1]
        mov     [rbp + L_P1], rax

# ---- dedupe identical chambers (translation, same start and shelter) into H_CP
        mov     dword ptr [r15 + H_NCH], 0
        xor     r12d, r12d                      # robot index
.Ldedupe:
        cmp     r12d, [r15 + H_NROB]
        jae     .Ldedupe_done
        mov     rbx, r12
        imul    rbx, rbx, CH_SIZE
        lea     rbx, [r15 + H_CH + rbx]         # A
        xor     r13d, r13d                      # j over distinct
.Ldd_j:
        cmp     r13d, [r15 + H_NCH]
        jae     .Ldd_new
        mov     rdi, [r15 + H_CP + r13*8]       # B
        mov     eax, [rdi + C_NCELL]
        cmp     eax, [rbx + C_NCELL]
        jne     .Ldd_next
        mov     eax, [rdi + C_X0]
        sub     eax, [rbx + C_X0]
        shl     eax, 8
        add     eax, [rdi + C_Y0]
        sub     eax, [rbx + C_Y0]               # delta
        mov     ecx, [rbx + C_START]
        movzx   ecx, word ptr [rbx + C_CELLPOS + rcx*2]
        add     ecx, eax
        mov     edx, [rdi + C_START]
        movzx   edx, word ptr [rdi + C_CELLPOS + rdx*2]
        cmp     ecx, edx
        jne     .Ldd_next
        mov     ecx, [rbx + C_GOAL]
        movzx   ecx, word ptr [rbx + C_CELLPOS + rcx*2]
        add     ecx, eax
        mov     edx, [rdi + C_GOAL]
        movzx   edx, word ptr [rdi + C_CELLPOS + rdx*2]
        cmp     ecx, edx
        jne     .Ldd_next
        mov     r8d, [rdi + C_ID]
        mov     ecx, [rbx + C_NCELL]
        xor     edx, edx                        # c
        mov     r9d, 1                          # all match
1:      movzx   esi, word ptr [rbx + C_CELLPOS + rdx*2]
        add     esi, eax
        movzx   esi, byte ptr [r15 + H_CID + rsi]
        cmp     esi, r8d
        sete    r10b
        movzx   r10d, r10b
        and     r9d, r10d
        inc     edx
        cmp     edx, ecx
        jb      1b
        test    r9d, r9d
        jnz     .Ldedupe_next                   # duplicate of B
.Ldd_next:
        inc     r13d
        jmp     .Ldd_j
.Ldd_new:
        mov     eax, [r15 + H_NCH]
        cmp     eax, MAXCH
        jae     .Lerr1
        mov     [r15 + H_CP + rax*8], rbx
        inc     dword ptr [r15 + H_NCH]
.Ldedupe_next:
        inc     r12d
        jmp     .Ldedupe
.Ldedupe_done:
        mov     r13, [r15 + H_STRIDE]           # restore (dedupe used r13)

# ---- mode, bits
        mov     ecx, [r15 + H_NCH]
        xor     eax, eax                        # max size
        xor     edx, edx
1:      mov     rdi, [r15 + H_CP + rdx*8]
        mov     esi, [rdi + C_NCELL]
        cmp     esi, eax
        cmova   eax, esi
        inc     edx
        cmp     edx, ecx
        jb      1b
        xor     edx, edx
        cmp     eax, 32
        seta    dl
        mov     [r15 + H_MODE], edx             # merged if a chamber has more than 32 cells
        lea     edi, [rax - 1]
        mov     esi, 1
        cmp     eax, 2
        jb      2f
        bsr     edi, edi
        lea     esi, [rdi + 1]                  # B = bsr(max-1)+1
2:      mov     [r15 + H_BITS], esi
        mov     eax, esi
        imul    eax, ecx
        cmp     eax, 64
        ja      .Lerr3
        mov     ecx, esi
        mov     rax, 1
        shl     rax, cl
        dec     rax
        mov     [r15 + H_BMASK], rax

        TICK    3                               # part 1 + dedupe + mode
# ---- per-chamber preparation (exact mode): shuffle controls and path letter masks
        xor     r12d, r12d
.Lprep:
        cmp     r12d, [r15 + H_NCH]
        jae     .Lprep_done
        mov     rbx, [r15 + H_CP + r12*8]
        cmp     dword ptr [r15 + H_MODE], 0
        jne     2f
        call    shufsel
        # letter masks of the path (for the supersequence ranking of the pairs)
        vpxor   xmm0, xmm0, xmm0
        vmovdqu [rbx + C_LMASK], xmm0
        vmovdqu [rbx + C_LMASK + 16], xmm0
        mov     ecx, [rbx + C_PLEN]
        dec     ecx
        xor     edx, edx
1:      cmp     edx, ecx
        jae     2f
        movzx   eax, byte ptr [rbx + C_SIGMA + rdx]
        bts     qword ptr [rbx + C_LMASK + rax*8], rdx
        inc     edx
        jmp     1b
2:      inc     r12d
        jmp     .Lprep
.Lprep_done:

        TICK    4                               # prep
# ---- pair descriptors (i < j), then in exact mode with many pairs keep the MAXPAIRS most
#      constraining ones: score = shortest common supersequence of the two paths, by a
#      bit-parallel LCS (paths of at most 31 letters fit one word)
        mov     qword ptr [r15 + H_POOLUSED], 0
        lea     rdi, [r15 + H_PAIRS]
        xor     edx, edx                        # descriptor count
        xor     ecx, ecx                        # i
.Lpd_i:
        lea     esi, [rcx + 1]                  # j
.Lpd_j:
        cmp     esi, [r15 + H_NCH]
        jae     .Lpd_inext
        mov     rax, rdx
        shl     rax, 4
        mov     byte ptr [rdi + rax + P_I], cl
        mov     byte ptr [rdi + rax + P_J], sil
        inc     edx
        inc     esi
        jmp     .Lpd_j
.Lpd_inext:
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      .Lpd_i
        mov     [r15 + H_NPAIRS], edx
        cmp     edx, MAXPAIRS
        jbe     .Lsel_done
        cmp     dword ptr [r15 + H_MODE], 0
        jne     .Lsel_done
        shl     edx, 4                          # byte length of the descriptor array
        xor     r8d, r8d
.Lscs:  movzx   eax, byte ptr [rdi + r8 + P_I]
        mov     r9, [r15 + H_CP + rax*8]        # A
        movzx   eax, byte ptr [rdi + r8 + P_J]
        mov     r10, [r15 + H_CP + rax*8]       # B
        mov     ecx, [r10 + C_PLEN]
        dec     ecx                             # m2
        mov     r11d, 1
        shlx    r11, r11, rcx
        dec     r11                             # V = low m2 bits
        mov     rsi, r11                        # full mask
        mov     ecx, [r9 + C_PLEN]
        dec     ecx                             # m1
        xor     eax, eax
1:      cmp     eax, ecx
        jae     2f
        movzx   ebx, byte ptr [r9 + C_SIGMA + rax]
        mov     rbx, [r10 + C_LMASK + rbx*8]
        and     rbx, r11                        # U = V & M[a]
        lea     r12, [r11 + rbx]                # V + U
        xor     r11, rbx                        # V ^ U
        or      r11, r12
        and     r11, rsi
        inc     eax
        jmp     1b
2:      popcnt  r11, r11                        # m2 - LCS
        add     r11d, ecx                       # SCS = m1 + m2 - LCS
        mov     word ptr [rdi + r8 + P_STRIDE], r11w
        add     r8d, 16
        cmp     r8d, edx
        jb      .Lscs
        # selection sort of the first MAXPAIRS descriptors by score
        mov     ecx, edx
        xor     r8d, r8d                        # byte offset of the slot to fill
2:      mov     r9d, r8d                        # best offset
        movzx   r10d, word ptr [rdi + r8 + P_STRIDE]
        lea     edx, [r8 + 16]
3:      cmp     edx, ecx
        jae     4f
        movzx   eax, word ptr [rdi + rdx + P_STRIDE]
        cmp     eax, r10d
        cmova   r10d, eax
        cmova   r9d, edx
        add     edx, 16
        jmp     3b
4:      vmovdqu xmm0, [rdi + r8]
        vmovdqu xmm1, [rdi + r9]
        vmovdqu [rdi + r8], xmm1
        vmovdqu [rdi + r9], xmm0
        add     r8d, 16
        cmp     r8d, MAXPAIRS * 16
        jb      2b
        mov     dword ptr [r15 + H_NPAIRS], MAXPAIRS
.Lsel_done:
# ---- pair tables
        xor     r12d, r12d                      # descriptor index
.Lpt:
        cmp     r12d, [r15 + H_NPAIRS]
        jae     .Lpairs_done
        mov     rdx, r12
        shl     rdx, 4
        lea     rdx, [r15 + H_PAIRS + rdx]
        movzx   eax, byte ptr [rdx + P_I]
        mov     rdi, [r15 + H_CP + rax*8]
        movzx   eax, byte ptr [rdx + P_J]
        mov     rsi, [r15 + H_CP + rax*8]
        cmp     dword ptr [r15 + H_MODE], 0
        je      1f
        call    merged_table
        jmp     2f
1:      call    sweep_table
2:      test    eax, eax
        jnz     .Lerr_code
        inc     r12d
        jmp     .Lpt
.Lpairs_done:
        mov     r13, [r15 + H_STRIDE]

        TICK    5                               # tables
# ---- astar tables: successor rows pre-shifted into the packed state (32 B per cell) and
#      per-cell heuristic data: distance | position << 16 | offset << 32 (exact mode:
#      position = cell, offset = 0, so the pair tables are indexed by cells)
        xor     r12d, r12d                      # i
        xor     r13d, r13d                      # shift
.Lprep2:
        cmp     r12d, [r15 + H_NCH]
        jae     .Lprep2_done
        mov     rbx, [r15 + H_CP + r12*8]
        mov     ecx, [rbx + C_NCELL]
        mov     rdi, r12
        shl     rdi, 16
        lea     rdi, [r15 + H_TRQ + rdi]
        mov     rsi, r12
        shl     rsi, 14
        lea     rsi, [r15 + H_PK + rsi]
        vmovd   xmm1, r13d
        xor     edx, edx                        # cell
        cmp     dword ptr [r15 + H_MODE], 0
        je      2f
1:      vpmovzxwq ymm0, qword ptr [rbx + C_TRANS + rdx*8]
        vpsllq  ymm0, ymm0, xmm1
        mov     rax, rdx
        shl     rax, 5
        vmovdqu [rdi + rax], ymm0
        movzx   eax, word ptr [rbx + C_DIST + rdx*2]
        movzx   r8d, word ptr [rbx + C_POS + rdx*2]
        movzx   r9d, word ptr [rbx + C_OFF + rdx*2]
        shl     r8, 16
        shl     r9, 32
        or      rax, r8
        or      rax, r9
        mov     [rsi + rdx*8], rax
        inc     edx
        cmp     edx, ecx
        jb      1b
        jmp     3f
2:      vpmovzxwq ymm0, qword ptr [rbx + C_TRANS + rdx*8]
        vpsllq  ymm0, ymm0, xmm1
        mov     rax, rdx
        shl     rax, 5
        vmovdqu [rdi + rax], ymm0
        movzx   eax, word ptr [rbx + C_DIST + rdx*2]
        mov     r8, r12
        shl     r8, 5
        add     r8, rdx
        mov     byte ptr [r15 + H_HX + HX_DIST + r8], al        # cells <= 32, distance < 256
        inc     edx
        cmp     edx, ecx
        jb      2b
3:      add     r13d, [r15 + H_BITS]
        inc     r12d
        jmp     .Lprep2
.Lprep2_done:
        mov     r13, [r15 + H_STRIDE]
        cmp     dword ptr [r15 + H_MODE], 0
        jne     8f
        # exact mode: per pair its chambers, table offset and kmax + 1
        xor     edx, edx
7:      cmp     edx, [r15 + H_NPAIRS]
        jae     .Lhx_done
        mov     rsi, rdx
        shl     rsi, 4
        movzx   r8d, byte ptr [r15 + H_PAIRS + rsi + P_I]
        movzx   r9d, byte ptr [r15 + H_PAIRS + rsi + P_J]
        mov     r10d, [r15 + H_PAIRS + rsi + P_KMAX]
        inc     r10d
        mov     rax, [r15 + H_PAIRS + rsi + P_TAB]
        sub     rax, r15
        sub     eax, H_POOL                     # the table's offset in the pool
        mov     byte ptr [r15 + H_HX + HX_I + rdx], r8b
        mov     byte ptr [r15 + H_HX + HX_J + rdx], r9b
        mov     [r15 + H_HX + HX_PB + rdx*4], eax
        mov     [r15 + H_HX + HX_KM + rdx*4], r10d
        inc     edx
        jmp     7b
.Lhx_done:
        lea     rax, [rip + heur_ex]
        jmp     9f
        # merged mode: straight-line versions for two or three collapsed chambers
8:      lea     rax, [rip + heur]
        mov     ecx, [r15 + H_NCH]
        lea     rdx, [rip + heur3m]
        cmp     ecx, 3
        cmove   rax, rdx
        lea     rdx, [rip + heur2m]
        cmp     ecx, 2
        cmove   rax, rdx
9:      mov     [r15 + H_HEURFN], rax
        xor     eax, eax
        cmp     dword ptr [r15 + H_NCH], 3      # with two chambers the pair table is exact:
        setae   al                              # the search is a straight line, a reserved
        mov     [r15 + H_RESV], eax             # node would only be a wasted expansion
# ---- A*
        call    astar
        test    eax, eax
        jnz     .Lerr_code
        TICK    6                               # astar
        imul    rdx, [rbp + L_P2]
        mov     [rbp + L_P2], rdx
        jmp     .Lgrid

.Lsolve_done:
        mov     rax, [rbp + L_P1]
        mov     rdi, [rbp + L_OUT1]
        mov     [rdi], rax
        mov     rax, [rbp + L_P2]
        mov     rdi, [rbp + L_OUT2]
        mov     [rdi], rax
        xor     eax, eax
.Lsolve_ret:
        mov     rbx, [rbp + L_RBX]
        mov     r12, [rbp + L_R12]
        mov     r13, [rbp + L_R13]
        mov     r14, [rbp + L_R14]
        mov     r15, [rbp + L_R15]
        leave
        ret
.Lerr1: mov     eax, 1
        jmp     .Lsolve_ret
.Lerr3: mov     eax, 3
        jmp     .Lsolve_ret
.Lerr_code:
        jmp     .Lsolve_ret
        .size   day10_solve, .-day10_solve


# ============================================================================ helpers
# Internal convention: r15 = handle, r14 = grid text, r13 = stride, rbp = solve's frame.
# Helpers clobber everything else unless noted.

# ---------------------------------------------------------------- flood
# flood(rdi = record, esi = x*256+y of the shelter, edx = id) -> eax error code
# Builds the chamber by one BFS from the shelter (cell 0): cells in BFS order (left in
# H_Q for pathinfo), trans table, bbox, tree flag, the robot's cell (C_START, -1 if the
# chamber has none), and for every cell its distance to the shelter with the parent and
# the letter toward it (H_PAR, H_PD).  Branch-free inner loop (cmov on wall/new): the
# per-new-cell fields are written at index ncell unconditionally, which is harmless when
# the neighbour is not new.  Walls are pre-marked in H_CID.
        .macro  FLOOD_DIR cposoff, d
        lea     r8d, [rbp + \cposoff]           # neighbour position
        movzx   r10d, byte ptr [r15 + H_CID + r8]       # 0xFF unvisited, 0xFE wall, else id
        cmp     r10d, 0xFE
        sete    al                              # al = wall
        cmp     r10d, 0xFF
        sete    r11b                            # r11b = new cell
        movzx   esi, word ptr [r15 + H_CIDX + r8*2]
        test    r11b, r11b
        cmovnz  esi, ecx                        # idx = new ? ncell : existing
        mov     word ptr [r15 + H_CIDX + r8*2], si
        test    al, al
        cmovz   r10d, r12d                      # wall keeps its mark, else this id
        mov     byte ptr [r15 + H_CID + r8], r10b
        mov     word ptr [rbx + C_CELLPOS + rcx*2], r8w
        mov     word ptr [r15 + H_Q + rdx*2], si
        mov     r10d, [rsp - 16]
        mov     word ptr [rbx + C_DIST + rcx*2], r10w   # distance of a new cell
        mov     word ptr [r15 + H_PAR + rcx*2], di      # its parent toward the shelter
        mov     byte ptr [r15 + H_PD + rcx], \d ^ 1     # and the letter that moves there
        movzx   r11d, r11b
        add     ecx, r11d
        add     edx, r11d
        mov     r10d, edi
        test    al, al
        cmovz   r10d, esi                       # trans = wall ? self : idx
        mov     word ptr [rbx + C_TRANS + rdi*8 + \d*2], r10w
        movzx   eax, al
        xor     eax, 1
        add     dword ptr [rbx + C_EDGES], eax
        .endm

flood:
        push    rbp
        mov     rbx, rdi
        mov     r12d, edx
        mov     ecx, 1                          # ncell
        mov     word ptr [rbx + C_CELLPOS], si
        mov     byte ptr [r15 + H_CID + rsi], dl
        mov     word ptr [r15 + H_CIDX + rsi*2], 0
        mov     word ptr [r15 + H_Q], 0
        mov     word ptr [rbx + C_DIST], 0
        mov     word ptr [r15 + H_PAR], 0
        mov     byte ptr [r15 + H_PD], 0
        mov     dword ptr [rbx + C_START], -1
        mov     dword ptr [rbx + C_GOAL], 0
        mov     dword ptr [rbx + C_EDGES], 0
        mov     edx, 1                          # qt
        xor     eax, eax
        mov     [rsp - 8], eax                  # qh (below the pushed rbp; red zone is ours)
.Lfl_loop:
        mov     eax, [rsp - 8]
        cmp     eax, edx
        jae     .Lfl_done
        movzx   edi, word ptr [r15 + H_Q + rax*2]   # s
        inc     eax
        mov     [rsp - 8], eax
        movzx   eax, word ptr [rbx + C_DIST + rdi*2]
        inc     eax
        mov     [rsp - 16], eax                 # distance of s's new neighbours
        movzx   ebp, word ptr [rbx + C_CELLPOS + rdi*2]  # pos
        mov     eax, ebp
        shr     eax, 8
        imul    rax, r13
        mov     r9d, ebp
        and     r9d, 255
        add     r9, rax
        add     r9, r14                         # cell text address
        mov     eax, [rbx + C_START]
        cmp     byte ptr [r9], '@'
        cmove   eax, edi
        mov     [rbx + C_START], eax
        FLOOD_DIR 1, 0
        FLOOD_DIR -1, 1
        FLOOD_DIR 256, 2
        FLOOD_DIR -256, 3
        cmp     ecx, MAXCELL
        ja      .Lfl_err2
        jmp     .Lfl_loop
.Lfl_done:
        pop     rbp
        mov     [rbx + C_NCELL], ecx
        # tree: edges == 2*(ncell-1)
        lea     eax, [rcx - 1]
        add     eax, eax
        xor     edx, edx
        cmp     eax, [rbx + C_EDGES]
        sete    dl
        mov     [rbx + C_TREE], edx
        # bbox origin
        mov     eax, 0xFFFF                     # min x
        mov     edx, 0xFFFF                     # min y
        xor     esi, esi
1:      movzx   edi, word ptr [rbx + C_CELLPOS + rsi*2]
        mov     r8d, edi
        shr     r8d, 8
        and     edi, 255
        cmp     r8d, eax
        cmovb   eax, r8d
        cmp     edi, edx
        cmovb   edx, edi
        inc     esi
        cmp     esi, ecx
        jb      1b
        mov     [rbx + C_X0], eax
        mov     [rbx + C_Y0], edx
        xor     eax, eax
        ret
.Lfl_err2:
        pop     rbp
        mov     eax, 2
        ret

# ---------------------------------------------------------------- pathinfo
# pathinfo(rbx = record) -> eax.  Start->shelter path, attach position/offset of every
# cell, and the per-letter predecessor masks of the collapsed automaton.  Called right
# after flood, while its BFS order, parents and letters are still in H_Q, H_PAR, H_PD.
pathinfo:
        # The flood left, for this chamber, the BFS order from the shelter in H_Q, each
        # cell's parent toward the shelter in H_PAR and the letter toward it in H_PD.
        # path: walk from the start to the shelter
        mov     edi, [rbx + C_START]
        mov     esi, [rbx + C_GOAL]
        xor     ecx, ecx
1:      cmp     ecx, MAXPATH
        jae     .Lpi_err
        mov     word ptr [rbx + C_PATH + rcx*2], di
        movzx   eax, byte ptr [r15 + H_PD + rdi]
        mov     byte ptr [rbx + C_SIGMA + rcx], al
        inc     ecx
        cmp     edi, esi
        je      2f
        movzx   edi, word ptr [r15 + H_PAR + rdi*2]
        jmp     1b
2:      mov     [rbx + C_PLEN], ecx
        # pos/off: path cells first, then every cell in distance order from its parent
        push    rcx
        mov     ecx, [rbx + C_NCELL]
        lea     rdi, [rbx + C_POS]
        mov     eax, INF16
        rep stosw
        pop     rcx
        xor     edx, edx
3:      movzx   esi, word ptr [rbx + C_PATH + rdx*2]
        mov     word ptr [rbx + C_POS + rsi*2], dx
        mov     word ptr [rbx + C_OFF + rsi*2], 0
        inc     edx
        cmp     edx, ecx
        jb      3b
        mov     ecx, [rbx + C_NCELL]
        xor     edx, edx
4:      movzx   edi, word ptr [r15 + H_Q + rdx*2]       # c
        movzx   esi, word ptr [r15 + H_PAR + rdi*2]     # parent (already done)
        movzx   eax, word ptr [rbx + C_POS + rdi*2]
        movzx   r8d, word ptr [rbx + C_POS + rsi*2]
        movzx   r9d, word ptr [rbx + C_OFF + rsi*2]
        inc     r9d
        xor     r10d, r10d
        cmp     eax, INF16
        cmove   eax, r8d                        # off the path: attach where the parent does
        cmove   r10d, r9d
        mov     word ptr [rbx + C_POS + rdi*2], ax
        mov     word ptr [rbx + C_OFF + rdi*2], r10w
        inc     edx
        cmp     edx, ecx
        jb      4b
        xor     eax, eax
        ret
.Lpi_err:
        mov     eax, 2
        ret

# ---------------------------------------------------------------- shufsel
# shufsel(rbx = record): per letter the vpshufb index (source column & 15, 0x80 for
# padding columns) and the high-half select byte (0x80 if the source column is >= 16).
shufsel:
        mov     ecx, [rbx + C_NCELL]
        .irp    d, 0, 1, 2, 3
        xor     edx, edx
1:      mov     eax, 0x80                        # padding
        xor     esi, esi
        cmp     edx, ecx
        jae     2f
        movzx   eax, word ptr [rbx + C_TRANS + rdx*8 + \d*2]
        mov     esi, eax
        and     eax, 15
        shr     esi, 4
        shl     esi, 7                          # 0x80 if source >= 16
2:      mov     byte ptr [rbx + C_SHUF + \d*32 + rdx], al
        mov     byte ptr [rbx + C_SEL + \d*32 + rdx], sil
        inc     edx
        cmp     edx, 32
        jb      1b
        .endr
        ret

# ---------------------------------------------------------------- sweep_table
# sweep_table(rdi = A (rows, <= 32 cells), rsi = B (columns), rdx = pair) -> eax
# Exact joint distance table D[a][b] (u8, stride 32) by layered sweeps: layer k marks
# every unreached state whose successor under some letter has value k.  The successor
# row of row a under letter d is row trans_A[a][d]; within it the columns are gathered by
# the vpshufb control of B (two 16-byte halves selected by vpblendvb).
        .macro  SW_LETTER d, shuf
        movzx   eax, word ptr [rbx + C_TRANS + r8*8 + \d*2]
        shl     eax, 5
        vmovdqu ymm7, [rdi + rax]               # successor row
        vpermq  ymm8, ymm7, 0x44
        vpermq  ymm9, ymm7, 0xEE
        vpshufb ymm8, ymm8, \shuf
        vpshufb ymm9, ymm9, \shuf
        vmovdqu ymm0, [r12 + C_SEL + \d*32]
        vpblendvb ymm8, ymm8, ymm9, ymm0
        vpcmpeqb ymm8, ymm8, ymm1
        vpor    ymm6, ymm6, ymm8
        .endm

sweep_table:
        push    r12
        push    r13
        push    rbx
        mov     rbx, rdi                        # A
        mov     r12, rsi                        # B
        mov     r13, rdx                        # pair
        mov     [rsp - 8], rdx                  # (r13 is reused by the layer loop)
        mov     rax, [r15 + H_POOLUSED]
        lea     rcx, [rax + 1024]
        cmp     rcx, POOL_SIZE
        ja      .Lsw_err4
        mov     [r15 + H_POOLUSED], rcx
        lea     rdi, [r15 + H_POOL + rax]       # D
        mov     [r13], rdi
        mov     word ptr [r13 + P_STRIDE], 32
        vpcmpeqb ymm15, ymm15, ymm15            # all 0xFF
        .irp    r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        vmovdqu [rdi + \r*32], ymm15
        .endr
        mov     eax, [rbx + C_GOAL]
        shl     eax, 5
        add     eax, [r12 + C_GOAL]
        mov     byte ptr [rdi + rax], 0
        mov     r9d, [rbx + C_START]
        shl     r9d, 5
        add     r9d, [r12 + C_START]            # start index
        # succ[a] = bit set of the rows reached from row a by one letter: a row can gain
        # states in a layer only if one of its successor rows gained some in the previous
        # layer (H_SPAD is free in exact mode)
        mov     r10d, [rbx + C_NCELL]
        xor     r8d, r8d
2:      xor     esi, esi
        .irp    d, 0, 1, 2, 3
        movzx   ecx, word ptr [rbx + C_TRANS + r8*8 + \d*2]
        bts     esi, ecx
        .endr
        mov     [r15 + H_SPAD + r8*4], esi
        inc     r8d
        cmp     r8d, r10d
        jb      2b
        mov     eax, [rbx + C_GOAL]
        xor     r13d, r13d
        bts     r13d, eax                       # rows changed in the previous layer
        xor     ecx, ecx                        # k
        vmovdqu ymm10, [r12 + C_SHUF]
        vmovdqu ymm11, [r12 + C_SHUF + 32]
        vmovdqu ymm12, [r12 + C_SHUF + 64]
        vmovdqu ymm13, [r12 + C_SHUF + 96]
.Lsw_layer:
        vmovd   xmm1, ecx
        vpbroadcastb ymm1, xmm1                 # k
        lea     eax, [rcx + 1]
        vmovd   xmm2, eax
        vpbroadcastb ymm2, xmm2                 # k+1
        xor     edx, edx                        # rows changed in this layer
        xor     r8d, r8d                        # a
.Lsw_row:
        test    r13d, [r15 + H_SPAD + r8*4]
        jz      .Lsw_rnext
        mov     r11d, r8d
        shl     r11d, 5
        vmovdqu ymm4, [rdi + r11]               # D row
        vpcmpeqb ymm5, ymm4, ymm15              # unreached lanes
        vpxor   ymm6, ymm6, ymm6                # hit
        SW_LETTER 0, ymm10
        SW_LETTER 1, ymm11
        SW_LETTER 2, ymm12
        SW_LETTER 3, ymm13
        vpand   ymm6, ymm6, ymm5                # newly reached
        vpblendvb ymm4, ymm4, ymm2, ymm6
        vmovdqu [rdi + r11], ymm4
        vptest  ymm6, ymm6
        jz      .Lsw_rnext
        bts     edx, r8d
.Lsw_rnext:
        inc     r8d
        cmp     r8d, r10d
        jb      .Lsw_row
        mov     r13d, edx
        inc     ecx
        cmp     ecx, 254
        jae     .Lsw_err6
        cmp     byte ptr [rdi + r9], 0xFF
        jne     .Lsw_found
        test    edx, edx
        jnz     .Lsw_layer
        mov     ecx, 0xFFFE                     # complete: unreached states are unreachable
.Lsw_found:
        mov     rdx, [rsp - 8]
        mov     [rdx + 12], ecx                 # kmax
        xor     eax, eax
.Lsw_ret:
        pop     rbx
        pop     r13
        pop     r12
        ret
.Lsw_err4:
        mov     eax, 4
        jmp     .Lsw_ret
.Lsw_err6:
        mov     eax, 6
        jmp     .Lsw_ret

# ---------------------------------------------------------------- merged_table
# merged_table(rdi = A, rsi = B, rdx = pair) -> eax
# Exact joint distance to the goal over (pa, pb) = (position of A on its path, position
# of B on its path) in the collapsed automaton: letter sigma[p] advances a walker at p,
# opp(sigma[p-1]) moves it back, anything else parks it (wall or side branch).
#
# Two walkers on the same path never swap order under a common instruction stream (the
# letter that moves the front one back differs from the letter that moves the rear one
# forward when they are adjacent), so the one ahead is home whenever the one behind is:
# D is monotone in pa and in pb, and an optimal stream never lowers pa + pb.  D is thus
# computed exactly by a sweep over the anti-diagonals k = pa + pb from the goal down:
#   D(pa, pb) = 1 + min over letters of D(next)       with next on diagonal k+1 or k+2
#   (both advance: s[pa] == t[pb]; A alone: s[pa] valid and B parks on it; B alone)
# followed by the sideways edges inside the diagonal, (pa, pb) <-> (pa+1, pb-1), which
# exist iff s[pa] == opp(t[pb-1]) (one advances while the other steps back): a distance
# transform along the diagonal, one forward and one backward pass over the edges.
#
# Layout: u16 T[k * RS + pa], RS = row stride in words (a multiple of 16, >= nA + 16);
# the diagonal k occupies columns max(0, k-LB) .. min(LA, k).  Cells outside that range
# are never written with meaning and never read unmasked (every neighbour read is
# masked by a letter condition that fails at the path ends through sentinel letters).
# The letters of A are copied to SP with a sentinel 0x7F before and after, those of B
# reversed to TRP with sentinel 0x7D, so that for the chunk starting at column a the
# letters s[a], s[a-1], t[pb], t[pb-1] are four contiguous 16-byte loads.
# 16 cells per iteration: three u16 neighbour vectors, saturating +1, masked by the
# widened letter conditions, min.  Edge bits of the diagonal are collected in H_EDGE.
        .set    SENT_A,  0x7F
        .set    SENT_B,  0x7D
# RELAX_F acc, s, mask, inc, t0, t1: acc = min(acc, acc[j-s] + s) where the byte mask
# says j is connected to j-s (the shift fills with zeros, which the mask excludes).
# RELAX_B likewise from j+s.
        .macro  RELAX_F acc, s, mask, inc, t0, t1
        vperm2i128 \t0, \acc, \acc, 0x08         # [0, acc.lo]
        vpalignr \t0, \acc, \t0, 16 - 2*\s        # acc[j-s]
        vpaddusw \t0, \t0, \inc
        vpmovsxbw \t1, \mask
        vpandn  \t1, \t1, ymm12                 # 0xFFFF where not connected
        vpor    \t0, \t0, \t1
        vpminuw \acc, \acc, \t0
        .endm
        .macro  RELAX_B acc, s, mask, inc, t0, t1
        vperm2i128 \t0, \acc, \acc, 0x81         # [acc.hi, 0]
        vpalignr \t0, \t0, \acc, 2*\s            # acc[j+s]
        vpaddusw \t0, \t0, \inc
        vpmovsxbw \t1, \mask
        vpandn  \t1, \t1, ymm12
        vpor    \t0, \t0, \t1
        vpminuw \acc, \acc, \t0
        .endm
        .section .rodata
        .p2align 5
.Lk2:   .fill   16, 2, 2
.Lk4:   .fill   16, 2, 4
.Lk8:   .fill   16, 2, 8
.Lbm:   .fill   15, 1, 0xFF
        .byte   0
        .fill   16, 1, 0
        .text
merged_table:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    rbp
        sub     rsp, 64
        .set    MT_LA,    0                     # dwords on the stack
        .set    MT_LB,    4
        .set    MT_RSB,   8                     # row stride in bytes
        .set    MT_K,     12
        .set    MT_A0,    16
        .set    MT_A1,    20
        .set    MT_NE,    24                    # number of edge bits of the diagonal
        .set    MT_ROWK,  32                    # qword: address of row k
        mov     rbx, rdi                        # A
        mov     r12, rsi                        # B
        cmp     dword ptr [rbx + C_TREE], 0
        je      .Lmt_err5
        cmp     dword ptr [r12 + C_TREE], 0
        je      .Lmt_err5
        mov     ecx, [rbx + C_PLEN]
        dec     ecx                             # LA
        mov     r8d, [r12 + C_PLEN]
        dec     r8d                             # LB
        mov     [rsp + MT_LA], ecx
        mov     [rsp + MT_LB], r8d
        lea     eax, [rcx + 32]
        and     eax, -16                        # RS >= LA + 17, multiple of 16
        mov     word ptr [rdx + P_STRIDE], ax
        add     eax, eax                        # RSB
        mov     [rsp + MT_RSB], eax
        mov     r14d, eax
        lea     esi, [rcx + r8 + 3]             # rows = LA + LB + 3 (two junk rows above)
        imul    rsi, rax                        # bytes
        mov     rax, [r15 + H_POOLUSED]
        lea     rdi, [rax + rsi]
        cmp     rdi, POOL_SIZE
        ja      .Lmt_err4
        mov     [r15 + H_POOLUSED], rdi
        lea     r13, [r15 + H_POOL + rax]       # T
        mov     [rdx + P_TAB], r13
        # ---- SP: sentinel, s[0..LA-1], sentinels
        lea     rdi, [r15 + H_SPAD]
        xor     esi, esi
1:      vmovdqu ymm0, [rbx + C_SIGMA + rsi]
        vmovdqu [rdi + 1 + rsi], ymm0
        add     esi, 32
        cmp     esi, ecx
        jb      1b
        mov     eax, SENT_A
        vmovd   xmm0, eax
        vpbroadcastb ymm0, xmm0
        lea     rsi, [rdi + 1 + rcx]            # SP + LA + 1
        vmovdqu [rsi], ymm0
        vmovdqu [rsi + 32], ymm0
        mov     byte ptr [rdi], SENT_A
        # ---- TRP: sentinel, t[LB-1], ..., t[0], sentinels
        lea     rdi, [r15 + H_TPAD]
        mov     byte ptr [rdi], SENT_B
        xor     esi, esi                        # j
2:      cmp     esi, r8d
        jae     3f
        mov     eax, r8d
        sub     eax, esi
        dec     eax                             # LB - 1 - j
        movzx   eax, byte ptr [r12 + C_SIGMA + rax]
        mov     [rdi + 1 + rsi], al
        inc     esi
        jmp     2b
3:      mov     eax, SENT_B
        vmovd   xmm0, eax
        vpbroadcastb ymm0, xmm0
        lea     rsi, [rdi + 1 + r8]             # TRP + LB + 1
        vmovdqu [rsi], ymm0
        vmovdqu [rsi + 32], ymm0
        # ---- goal cell: row LA+LB, column LA
        lea     eax, [rcx + r8]                 # k = LA + LB
        imul    eax, r14d
        lea     rax, [r13 + rax]
        mov     word ptr [rax + rcx*2], 0
        mov     [rsp + MT_ROWK], rax
        # ---- constants
        mov     eax, 0x01010101
        vmovd   xmm15, eax
        vpbroadcastd ymm15, xmm15              # bytes 1: opp(letter) = letter ^ 1
        mov     eax, 0x04040404
        vmovd   xmm14, eax
        vpbroadcastd ymm14, xmm14              # bytes 4: a letter is < 4, sentinels are not
        mov     eax, 1
        vmovd   xmm13, eax
        vpbroadcastw ymm13, xmm13              # words 1
        vpcmpeqb ymm12, ymm12, ymm12           # all ones
        lea     eax, [rcx + r8 - 1]
        mov     [rsp + MT_K], eax               # k = LA + LB - 1
        test    eax, eax
        js      .Lmt_done
.Lmt_diag:
        mov     ecx, [rsp + MT_K]
        mov     r8d, [rsp + MT_LB]
        mov     eax, ecx
        sub     eax, r8d                        # k - LB
        xor     edx, edx
        test    eax, eax
        cmovs   eax, edx
        mov     [rsp + MT_A0], eax              # a0 = max(0, k - LB)
        mov     edx, [rsp + MT_LA]
        cmp     ecx, edx
        cmovb   edx, ecx
        mov     [rsp + MT_A1], edx              # a1 = min(LA, k)
        sub     edx, eax
        mov     [rsp + MT_NE], edx              # edges: a0 .. a1-1
        mov     rdi, [rsp + MT_ROWK]
        sub     rdi, r14                        # row k
        mov     [rsp + MT_ROWK], rdi
        lea     r9, [rdi + r14]                 # row k+1
        lea     r10, [r9 + r14]                 # row k+2
        lea     r11, [r15 + H_TPAD]
        add     r11, r8
        sub     r11, rcx                        # TRP + LB - k: t[pb] of column a is at +a
        lea     rbp, [r15 + H_SPAD]
        vpxor   ymm0, ymm0, ymm0
        vmovdqu [r15 + H_EDGE], ymm0
        vmovdqu [r15 + H_EDGE + 32], ymm0
        xor     esi, esi                        # bit offset of the chunk
        mov     ecx, eax                        # a
.Lmt_chunk:
        vmovdqu ymm1, [r9 + rcx*2 + 2]          # V1: (a+1, pb)   A alone
        vmovdqu ymm2, [r9 + rcx*2]              # V2: (a, pb+1)   B alone
        vmovdqu ymm3, [r10 + rcx*2 + 2]         # V3: (a+1, pb+1) both
        vmovdqu xmm4, [rbp + rcx + 1]           # s[a]
        vmovdqu xmm5, [rbp + rcx]               # s[a-1]
        vmovdqu xmm6, [r11 + rcx]               # t[pb]
        vmovdqu xmm7, [r11 + rcx + 1]           # t[pb-1]
        vpxor   xmm7, xmm7, xmm15               # opp(t[pb-1])
        vpxor   xmm5, xmm5, xmm15               # opp(s[a-1])
        vpcmpeqb xmm8, xmm4, xmm6               # both advance
        vpcmpeqb xmm9, xmm4, xmm7               # s[a] steps B back: sideways edge a <-> a+1
        vpcmpeqb xmm10, xmm6, xmm5              # t[pb] steps A back
        vpcmpgtb xmm11, xmm14, xmm4             # s[a] is a letter (A can advance)
        vpcmpgtb xmm0, xmm14, xmm6              # t[pb] is a letter
        vpor    xmm7, xmm8, xmm9
        vpandn  xmm11, xmm7, xmm11              # c1 = valid_s & !both & !edge
        vpor    xmm10, xmm10, xmm8
        vpandn  xmm10, xmm10, xmm0              # c2 = valid_t & !both & !(t steps A back)
        vpmovsxbw ymm11, xmm11
        vpmovsxbw ymm10, xmm10
        vpmovsxbw ymm8, xmm8
        vpaddusw ymm1, ymm1, ymm13
        vpaddusw ymm2, ymm2, ymm13
        vpaddusw ymm3, ymm3, ymm13
        vpandn  ymm11, ymm11, ymm12             # !c1 -> 0xFFFF
        vpandn  ymm10, ymm10, ymm12
        vpandn  ymm8, ymm8, ymm12
        vpor    ymm1, ymm1, ymm11
        vpor    ymm2, ymm2, ymm10
        vpor    ymm3, ymm3, ymm8
        vpminuw ymm1, ymm1, ymm2
        vpminuw ymm1, ymm1, ymm3
        # ---- distance transform inside the chunk: log-step scans over the sideways
        #      edges, forward (from j-s, into ymm1) and backward (from j+s, into ymm5)
        #      as two independent chains, then min.  c_s / b_s are the byte masks
        #      "connected to j-s / j+s" with zero fill: nothing crosses the chunk border
        #      here, the border runs are relaxed by the scalar pass below.
        vpmovmskb eax, xmm9                     # edge bits of the chunk
        vpslldq xmm2, xmm9, 1                   # c1
        vpslldq xmm3, xmm2, 1
        vpand   xmm3, xmm3, xmm2                # c2
        vpslldq xmm4, xmm3, 2
        vpand   xmm4, xmm4, xmm3                # c4
        vpand   xmm11, xmm9, [rip + .Lbm]       # b1: the last cell's edge leaves the chunk
        vpsrldq xmm6, xmm11, 1
        vpand   xmm6, xmm6, xmm11               # b2
        vpsrldq xmm7, xmm6, 2
        vpand   xmm7, xmm7, xmm6                # b4
        vmovdqa ymm5, ymm1
        RELAX_F ymm1, 1, xmm2, ymm13, ymm0, ymm10
        RELAX_B ymm5, 1, xmm11, ymm13, ymm0, ymm10
        RELAX_F ymm1, 2, xmm3, [rip + .Lk2], ymm0, ymm10
        RELAX_B ymm5, 2, xmm6, [rip + .Lk2], ymm0, ymm10
        RELAX_F ymm1, 4, xmm4, [rip + .Lk4], ymm0, ymm10
        RELAX_B ymm5, 4, xmm7, [rip + .Lk4], ymm0, ymm10
        mov     edx, eax                        # a run of 8 edges in the chunk?
        shr     edx, 1
        and     edx, eax
        mov     r8d, edx
        shr     r8d, 2
        and     edx, r8d
        mov     r8d, edx
        shr     r8d, 4
        test    edx, r8d
        jz      3f
        vpslldq xmm2, xmm4, 4
        vpand   xmm2, xmm2, xmm4                # c8
        vpsrldq xmm6, xmm7, 4
        vpand   xmm6, xmm6, xmm7                # b8
        RELAX_F ymm1, 8, xmm2, [rip + .Lk8], ymm0, ymm10
        RELAX_B ymm5, 8, xmm6, [rip + .Lk8], ymm0, ymm10
3:      vpminuw ymm1, ymm1, ymm5
        vmovdqu [rdi + rcx*2], ymm1
        mov     edx, esi
        shr     edx, 6
        shlx    rax, rax, rsi                   # chunk offsets are multiples of 16: one qword
        or      [r15 + H_EDGE + rdx*8], rax
        add     esi, 16
        add     ecx, 16
        cmp     ecx, [rsp + MT_A1]
        jbe     .Lmt_chunk
        # ---- runs of sideways edges across chunk borders: from every border edge
        #      (bit 16m-1) relax forward along the run, then, from the highest border
        #      down, backward; inside the chunks the transform is already done.
        mov     edx, [rsp + MT_NE]
        test    edx, edx
        jz      .Lmt_next
        mov     r8d, [rsp + MT_A0]
        lea     rdi, [rdi + r8*2]               # D[a0]
        mov     r9d, edx
        shr     r9d, 6                          # last qword index
        mov     r11, 0x8000800080008000
        xor     ecx, ecx                        # q
6:      mov     rax, [r15 + H_EDGE + rcx*8]
        and     rax, r11
        mov     edx, ecx
        shl     edx, 6
7:      test    rax, rax
        jz      8f
        tzcnt   r8, rax
        blsr    rax, rax
        add     r8d, edx                        # edge i: cells i, i+1
12:     movzx   esi, word ptr [rdi + r8*2]
        inc     esi
        movzx   r10d, word ptr [rdi + r8*2 + 2]
        cmp     esi, r10d
        cmovae  esi, r10d
        mov     word ptr [rdi + r8*2 + 2], si
        inc     r8d
        mov     r10d, r8d
        shr     r10d, 6
        mov     r10, [r15 + H_EDGE + r10*8]
        bt      r10, r8
        jc      12b
        jmp     7b
8:      inc     ecx
        cmp     ecx, r9d
        jbe     6b
        mov     ecx, r9d
9:      mov     rax, [r15 + H_EDGE + rcx*8]
        and     rax, r11
        mov     edx, ecx
        shl     edx, 6
10:     test    rax, rax
        jz      11f
        lzcnt   r8, rax
        xor     r8d, 63                         # highest set bit
        btr     rax, r8
        add     r8d, edx                        # edge i: cells i, i+1
13:     movzx   esi, word ptr [rdi + r8*2 + 2]
        inc     esi
        movzx   r10d, word ptr [rdi + r8*2]
        cmp     esi, r10d
        cmovae  esi, r10d
        mov     word ptr [rdi + r8*2], si
        dec     r8d
        js      10b
        mov     r10d, r8d
        shr     r10d, 6
        mov     r10, [r15 + H_EDGE + r10*8]
        bt      r10, r8
        jc      13b
        jmp     10b
11:     dec     ecx
        jns     9b
.Lmt_next:
        dec     dword ptr [rsp + MT_K]
        jns     .Lmt_diag
.Lmt_done:
        xor     eax, eax
.Lmt_ret:
        add     rsp, 64
        pop     rbp
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret
.Lmt_err4:
        mov     eax, 4
        jmp     .Lmt_ret
.Lmt_err5:
        mov     eax, 5
        jmp     .Lmt_ret

# ---------------------------------------------------------------- heur
# heur(rdi = packed state) -> eax = h, >= 0xFFFF means the state cannot reach the goal.
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11 and ymm0-ymm8; uses solve's frame (rbp).
# Merged mode, any number of chambers: per chamber one qword of H_PK gives distance |
# position << 16 | offset << 32; h = max of the distances and of the pair bounds
# T[pos_i + pos_j][pos_i] + min(off_i, off_j).
heur:
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        xor     r11d, r11d                      # h
        xor     ecx, ecx                        # i
        xor     edx, edx                        # shift
        lea     rsi, [r15 + H_PK]
1:      shrx    rax, rdi, rdx
        and     rax, r9                         # cell
        mov     rax, [rsi + rax*8]
        movzx   r10d, ax                        # distance to the shelter
        cmp     r10d, r11d
        cmova   r11d, r10d
        shr     rax, 16
        movzx   r10d, ax
        mov     [rbp + L_POS + rcx*4], r10d
        shr     rax, 16
        mov     [rbp + L_OFF + rcx*4], eax
        add     rsi, 0x4000
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      1b
        lea     r10, [r15 + H_PAIRS]
        mov     ecx, [r15 + H_NPAIRS]
        shl     ecx, 4
        add     rcx, r10                        # end
.Lh_m_p:
        movzx   eax, byte ptr [r10 + P_I]
        movzx   edx, byte ptr [r10 + P_J]
        mov     esi, [rbp + L_POS + rax*4]      # pos_i
        mov     edi, [rbp + L_POS + rdx*4]      # pos_j
        add     edi, esi                        # k = pos_i + pos_j
        movzx   r8d, word ptr [r10 + P_STRIDE]
        imul    edi, r8d
        add     edi, esi                        # T[k * RS + pos_i]
        mov     r8, [r10 + P_TAB]
        movzx   esi, word ptr [r8 + rdi*2]
        mov     r8d, [rbp + L_OFF + rax*4]
        mov     r9d, [rbp + L_OFF + rdx*4]
        cmp     r9d, r8d
        cmovb   r8d, r9d                        # min(off_i, off_j)
        add     esi, r8d
        cmp     esi, r11d
        cmova   r11d, esi
        add     r10, 16
        cmp     r10, rcx
        jb      .Lh_m_p
        mov     eax, r11d
        ret

# heur_ex: exact mode (chambers of <= 32 cells, cell x cell u8 pair tables, at most 16
# pairs).  The cells are extracted to 16 bytes and the distances looked up per chamber;
# then every pair reads T_p[cell_i * 32 + cell_j] through the small H_HX tables
# (chambers, table offset, kmax + 1 per pair), 0xFF meaning not reached by the table's
# sweep, i.e. at least kmax + 1.
heur_ex:
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        mov     ecx, [r15 + H_NCH]
        xor     r11d, r11d                      # h
        xor     edx, edx                        # shift
        lea     rsi, [r15 + H_HX + HX_DIST]
        lea     r10, [rbp + L_POS]              # the cells, one byte each
1:      shrx    rax, rdi, rdx
        and     rax, r9                         # cell
        mov     byte ptr [r10], al
        movzx   eax, byte ptr [rsi + rax]       # distance to the shelter
        cmp     eax, r11d
        cmova   r11d, eax
        add     rsi, 32
        inc     r10
        add     edx, r8d
        dec     ecx
        jnz     1b
        # the pairs
        lea     r10, [r15 + H_HX]
        lea     rsi, [r15 + H_POOL]
        mov     ecx, [r15 + H_NPAIRS]
        xor     r8d, r8d                        # p
2:      movzx   eax, byte ptr [r10 + HX_I + r8]
        movzx   edx, byte ptr [r10 + HX_J + r8]
        movzx   eax, byte ptr [rbp + L_POS + rax]
        movzx   edx, byte ptr [rbp + L_POS + rdx]
        shl     eax, 5
        add     eax, edx
        add     eax, [r10 + HX_PB + r8*4]
        movzx   eax, byte ptr [rsi + rax]
        cmp     eax, 0xFF
        cmove   eax, [r10 + HX_KM + r8*4]       # not reached by the sweep: kmax + 1
        cmp     eax, r11d
        cmova   r11d, eax
        inc     r8d
        cmp     r8d, ecx
        jb      2b
        mov     eax, r11d
        ret

# heur2m / heur3m: heur for merged mode with exactly two / three chambers, straight-line
# (pair descriptors are (0,1) and, for three, (0,2), (1,2)).  Same contract as heur.
        .macro  PAIRM n, pi, pj, oi, oj
        mov     ecx, \pi
        add     ecx, \pj                        # k = pos_i + pos_j
        movzx   edi, word ptr [r15 + H_PAIRS + \n*16 + P_STRIDE]
        imul    ecx, edi
        add     ecx, \pi
        mov     rdi, [r15 + H_PAIRS + \n*16 + P_TAB]
        movzx   ecx, word ptr [rdi + rcx*2]     # T[k * RS + pos_i]
        mov     edi, \oi
        cmp     \oj, edi
        cmovb   edi, \oj                        # min(off_i, off_j)
        add     ecx, edi
        cmp     ecx, r11d
        cmova   r11d, ecx
        .endm
heur3m:
        mov     ecx, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        mov     rax, rdi
        and     rax, r9                         # cell 0
        shrx    rdx, rdi, rcx
        and     rdx, r9                         # cell 1
        add     ecx, ecx
        shrx    rsi, rdi, rcx
        and     rsi, r9                         # cell 2
        mov     rax, [r15 + H_PK + rax*8]       # dist | pos << 16 | off << 32
        mov     rdx, [r15 + H_PK + 0x4000 + rdx*8]
        mov     rsi, [r15 + H_PK + 0x8000 + rsi*8]
        movzx   r11d, ax                        # h = max distance
        movzx   ecx, dx
        cmp     ecx, r11d
        cmova   r11d, ecx
        movzx   ecx, si
        cmp     ecx, r11d
        cmova   r11d, ecx
        shr     rax, 16
        shr     rdx, 16
        shr     rsi, 16
        movzx   r8d, ax                         # pos 0
        movzx   r9d, dx                         # pos 1
        movzx   r10d, si                        # pos 2
        shr     rax, 16                         # off 0
        shr     rdx, 16                         # off 1
        shr     rsi, 16                         # off 2
        PAIRM   0, r8d, r9d, eax, edx
        PAIRM   1, r8d, r10d, eax, esi
        PAIRM   2, r9d, r10d, edx, esi
        mov     eax, r11d
        ret
heur2m:
        mov     ecx, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        mov     rax, rdi
        and     rax, r9                         # cell 0
        shrx    rdx, rdi, rcx
        and     rdx, r9                         # cell 1
        mov     rax, [r15 + H_PK + rax*8]
        mov     rdx, [r15 + H_PK + 0x4000 + rdx*8]
        movzx   r11d, ax
        movzx   ecx, dx
        cmp     ecx, r11d
        cmova   r11d, ecx
        shr     rax, 16
        shr     rdx, 16
        movzx   r8d, ax                         # pos 0
        movzx   r9d, dx                         # pos 1
        shr     rax, 16                         # off 0
        shr     rdx, 16                         # off 1
        PAIRM   0, r8d, r9d, eax, edx
        mov     eax, r11d
        ret

# ---------------------------------------------------------------- astar
# astar() -> eax error, rdx answer.  Clobbers rbx, r12-r14 and the scratch registers.
# Hash slot: state (8), gen<<16 | best g (4).  Node: state (8), next (2), g (2), slot (4);
# the slot saves the probe when the node is popped (a stale node has g above the slot's).
# Open list: bucket f holds 128 sub-buckets h' = min(f - g, 127), each a LIFO list with
# its head in H_HEAD2[f*128 + h'] and its occupancy bit in the 128-bit mask H_FMASK[f].
# The pop takes the smallest f, then the smallest h' (the deepest node): among equal f
# this prefers the node nearest the goal, which saves expansions.  Only the masks are
# cleared per search; a head is meaningful only where its bit is set.
        .set    N_ST,   0
        .set    N_NEXT, 8
        .set    N_G,    10
        .set    N_SLOT, 12
        .set    S_KEY,  0
        .set    S_VAL,  8

# PUSH: node for state r12, g = bx, hash slot eax, h = esi, f = edi.  Clobbers rax, rcx,
# rdx, r8-r11; lowers the cursor r14d if f is below it.
        .macro  PUSH
        mov     edx, [rbp + L_T1]               # narena
        cmp     edx, MAXNODES
        jae     .Las_err6
        mov     rcx, rdx
        shl     rcx, 4
        lea     rcx, [r15 + H_ARENA + rcx]      # node
        mov     [rcx + N_ST], r12
        mov     word ptr [rcx + N_G], bx
        mov     [rcx + N_SLOT], eax
        mov     eax, 127
        cmp     esi, eax
        cmovb   eax, esi                        # h' = min(h, 127)
        mov     r8d, edi
        shl     r8d, 7
        or      r8d, eax                        # f * 128 + h'
        mov     r9d, eax
        shr     r9d, 6
        lea     r9d, [r9 + rdi*2]
        shl     r9d, 3                          # f * 16 + (h' >> 6) * 8: the mask qword
        mov     r11, [r15 + H_FMASK + r9]
        bts     r11, rax                        # CF: sub-bucket was occupied (bit h' & 63)
        mov     [r15 + H_FMASK + r9], r11
        mov     r10d, [r15 + H_HEAD2 + r8*4]    # old head (meaningless if it was not)
        mov     r11d, 0xFFFF
        cmovnc  r10d, r11d
        mov     [rcx + N_NEXT], r10w
        mov     [r15 + H_HEAD2 + r8*4], edx
        inc     edx
        mov     [rbp + L_T1], edx
        cmp     edi, r14d
        cmovb   r14d, edi                       # keeps the cursor valid even if f dropped
        .endm

astar:
        mov     eax, [r15 + H_GEN]
        inc     eax
        and     eax, 0x7FFF
        jnz     1f
        inc     eax                             # never 0 (fresh memory)
1:      mov     [r15 + H_GEN], eax
        mov     [rbp + L_T2], eax               # gen
        lea     rdi, [r15 + H_FMASK]
        mov     ecx, MAXF * 2
        xor     eax, eax
        rep stosq                               # every sub-bucket empty
        mov     dword ptr [rbp + L_T1], 0       # narena
        # start and goal
        xor     r12d, r12d                      # start
        xor     r13d, r13d                      # goal
        xor     ecx, ecx
        xor     edx, edx                        # shift
        mov     r8d, [r15 + H_BITS]
2:      mov     rsi, [r15 + H_CP + rcx*8]
        mov     eax, [rsi + C_START]
        shlx    rax, rax, rdx
        or      r12, rax
        mov     eax, [rsi + C_GOAL]
        shlx    rax, rax, rdx
        or      r13, rax
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      2b
        mov     [rbp + L_GOAL], r13
        mov     rdi, r12
        call    [r15 + H_HEURFN]
        cmp     eax, INF16
        jae     .Las_err7
        mov     r14d, eax                       # f = h(start)
        # insert the start, g = 0
        mov     rax, HASHMUL
        imul    rax, r12
        shr     rax, 64 - HBITS
        mov     ecx, [rbp + L_T2]
        shl     ecx, 16
3:      mov     rdx, rax
        shl     rdx, 4
        mov     esi, [r15 + H_HTAB + rdx + S_VAL]
        shr     esi, 16
        cmp     esi, [rbp + L_T2]
        jne     4f
        inc     eax
        and     eax, (1 << HBITS) - 1
        jmp     3b
4:      mov     [r15 + H_HTAB + rdx + S_KEY], r12
        mov     [r15 + H_HTAB + rdx + S_VAL], ecx
        xor     ebx, ebx                        # g
        mov     esi, r14d                       # h
        mov     edi, r14d                       # f
        PUSH

# POPNODE none: take the deepest node of bucket f = r14d (rdi = node, or jump to none
# when the bucket is empty).  Clobbers rax, rcx, rdx, rsi, r8.
        .macro  POPNODE none
        mov     rax, r14
        shl     rax, 4
        mov     rcx, [r15 + H_FMASK + rax]      # sub-buckets 0..63
        mov     rdx, [r15 + H_FMASK + rax + 8]  # 64..127
        mov     rsi, rcx
        or      rsi, rdx
        jz      \none
        tzcnt   rsi, rcx                        # 64 when the low half is empty
        tzcnt   rdi, rdx
        add     edi, 64
        test    rcx, rcx
        cmovz   esi, edi                        # h' of the first occupied sub-bucket
        mov     r8d, r14d
        shl     r8d, 7
        or      r8d, esi                        # f * 128 + h'
        mov     eax, [r15 + H_HEAD2 + r8*4]     # node index
        mov     rdi, rax
        shl     rdi, 4
        lea     rdi, [r15 + H_ARENA + rdi]      # node
        movzx   ecx, word ptr [rdi + N_NEXT]
        mov     [r15 + H_HEAD2 + r8*4], ecx
        cmp     ecx, 0xFFFF
        jne     1f
        mov     eax, esi
        shr     eax, 6
        lea     eax, [rax + r14*2]
        shl     eax, 3                          # the mask qword of (f, h')
        mov     rcx, [r15 + H_FMASK + rax]
        btr     rcx, rsi                        # list now empty
        mov     [r15 + H_FMASK + rax], rcx
1:
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xA0]  # pops
#endif
        .endm

# With three or more chambers the expansion keeps one node in reserve (L_B): it is taken
# from the bucket before the current node's successors are pushed, so its chain of loads
# does not wait for them and the two expansions overlap.  Every open node has f >= the
# cursor (consistent heuristic), so the reserve still has the minimum f when its turn
# comes.  With two chambers the heuristic is exact and the reserve is not used.
.Las_pop:
        cmp     r14d, MAXF
        jae     .Las_err7
        POPNODE .Las_nextf
        mov     qword ptr [rbp + L_B], 0
        jmp     .Las_check
.Las_nextf:
        inc     r14d
        jmp     .Las_pop
.Las_check:
        mov     r12, [rdi + N_ST]               # s
        movzx   ebx, word ptr [rdi + N_G]       # g
        mov     eax, [rdi + N_SLOT]
        shl     rax, 4
        movzx   r11d, word ptr [r15 + H_HTAB + rax + S_VAL]     # best g of s
        cmp     r11d, ebx
        jb      .Las_after                      # stale: a better g was found later
        cmp     r12, [rbp + L_GOAL]
        je      .Las_goal
        cmp     qword ptr [rbp + L_B], 0
        jne     .Las_expand
        cmp     dword ptr [r15 + H_RESV], 0
        je      .Las_expand
        POPNODE .Las_expand                     # reserve the next node of this bucket
        mov     [rbp + L_B], rdi
.Las_expand:
        # successors: lane d of ymm0 = state after letter d (OR of the pre-shifted rows)
        vpxor   ymm0, ymm0, ymm0
        xor     ecx, ecx
        xor     edx, edx                        # shift
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        lea     rsi, [r15 + H_TRQ]
5:      shrx    rax, r12, rdx
        and     rax, r9                         # cell
        shl     rax, 5
        vpor    ymm0, ymm0, [rsi + rax]
        add     rsi, 0x10000
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      5b
        vmovdqu [rbp + L_SUCC], ymm0
        # hash the four successors now and prefetch their slots
        mov     rcx, HASHMUL
        .irp    d, 0, 1, 2, 3
        mov     rax, [rbp + L_SUCC + \d*8]
        imul    rax, rcx
        shr     rax, 64 - HBITS
        mov     [rbp + L_SLOT + \d*4], eax
        shl     rax, 4
        prefetcht0 [r15 + H_HTAB + rax]
        .endr
#ifdef PROFILE
        mov     [rbp + L_EXP], r12
#endif
        inc     ebx                             # g2
        xor     r13d, r13d                      # d
.Las_succ:
        mov     r12, [rbp + L_SUCC + r13*8]     # t
#ifdef PROFILE
        xor     eax, eax
        cmp     r12, [rbp + L_EXP]
        sete    al
        add     [r15 + H_DBG + 0xC0], rax       # identity successors
#endif
        mov     eax, [rbp + L_SLOT + r13*4]
        mov     r8d, [rbp + L_T2]               # gen
6:      mov     rsi, rax
        shl     rsi, 4
        mov     edx, [r15 + H_HTAB + rsi + S_VAL]
        mov     ecx, edx
        shr     ecx, 16
        cmp     ecx, r8d                        # live slot?
        setne   r9b
        cmp     [r15 + H_HTAB + rsi + S_KEY], r12
        sete    r10b                            # ours
        or      r9b, r10b
        jnz     7f                              # free or ours: the probe ends (the common case)
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xB0]  # probe collisions
#endif
        inc     eax
        and     eax, (1 << HBITS) - 1
        jmp     6b
7:      # stored g = live ? g : INF, without a data-dependent branch
        mov     edi, INF16
        and     edx, 0xFFFF
        cmp     ecx, r8d
        cmovne  edx, edi
        cmp     ebx, edx
        jae     .Las_next                       # not an improvement
        mov     [r15 + H_HTAB + rsi + S_KEY], r12
        mov     edx, r8d
        shl     edx, 16
        or      edx, ebx
        mov     [r15 + H_HTAB + rsi + S_VAL], edx
        mov     [rbp + L_T3], eax               # slot
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xA8]  # heur calls
#endif
        mov     rdi, r12
        call    [r15 + H_HEURFN]
        cmp     eax, INF16
        jae     .Las_next                       # dead end
        mov     esi, eax                        # h
        lea     edi, [rax + rbx]                # f2
        cmp     edi, MAXF
        jae     .Las_err6
        mov     eax, [rbp + L_T3]
        PUSH
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xB8]  # pushes
#endif
.Las_next:
        inc     r13d
        cmp     r13d, 4
        jb      .Las_succ
.Las_after:
        mov     rdi, [rbp + L_B]                # the reserved node, if any
        test    rdi, rdi
        jz      .Las_pop
        mov     qword ptr [rbp + L_B], 0
        jmp     .Las_check
.Las_goal:
        mov     edx, ebx
        xor     eax, eax
        ret
.Las_err6:
        mov     eax, 6
        ret
.Las_err7:
        mov     eax, 7
        ret

        .section .note.GNU-stack,"",@progbits
