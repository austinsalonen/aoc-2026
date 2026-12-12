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
# Part 2 is A* over the joint state (one cell per distinct chamber, packed B bits each
# into a qword) with a bucket queue on f = g + h and an open-addressing hash of best g.
# The heuristic is the max of
#   * each robot's own distance to its shelter,
#   * for every pair of chambers the exact joint distance of the pair ("pair table"):
#       small chambers (<= 32 cells)  exact table over cell x cell, u8, built by a SIMD
#                                     sweep (each layer gathers the successor rows with
#                                     vpshufb and marks the unreached states hit by it)
#       large chambers (trees)        the chamber is collapsed onto the start-shelter path:
#                                     cell -> (position of its attach point, distance to
#                                     it); a position may park for free when the path cell
#                                     is blocked or has a side branch.  The table over
#                                     position x position (u16) is built by a layered,
#                                     branch-free backward BFS: a byte per state holds the
#                                     8 neighbour offsets (da,db) that lead to it, a
#                                     256-entry table turns the byte into the offsets.
#                                     Big tables only search a band around the diagonal;
#                                     the ring of cells around the band is seeded with the
#                                     shortest common supersequence of the two remaining
#                                     paths (a bit-parallel LCS), so in-band values stay
#                                     lower bounds, and out-of-band cells give no bound.
#                                     h adds min(distance to attach point) of the pair.
#   Both tables stop at the layer that reaches the start; unreached states then count as
#   one layer more (still a lower bound), written into the table once it is built so a
#   lookup is a plain load.  With many small chambers only the MAXPAIRS pairs whose paths
#   have the longest common supersequence get a table.  heur_setup picks the evaluator:
#   small chambers gather eight pair lookups per vpgatherdd (chambers in no pair read
#   their own distance in a "self" lane); 2 or 3 large chambers have register-only
#   versions.  The code is instruction bound (IPC above 3, almost no mispredictions), so
#   every hot loop is written for instruction count.  Everything but
#   the band fallback is consistent, so f rarely decreases; a decrease just resets the
#   bucket cursor and states are reopened when a better g appears.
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
        .set    H_HFN,      88              # heuristic for this maze (heur_setup)
        .set    H_NGRP,     96              # gather groups of the exact-mode heuristic
        .set    H_IDENT,    0x100           # 2048 u16: 0,1,2,...   (pos array of exact mode)
        .set    H_ZERO,     0x1100          # 2048 u16 zero         (off array of exact mode)
        .set    H_LUTOFF,   0x2100          # 256 x 8 dwords: offsets of the set bits of a mask, stride 512
        .set    H_LUTOFF64, 0xA000          # same for strides 64, 128, 256 (8 KB each)
        .set    H_CNT8,     0x4100          # 256 bytes: popcount
        .set    H_LUT8,     0x4200          # 64 bytes: LUT8[ma*8+mb]
        .set    H_CP,       0x4300          # 16 qwords: distinct chamber records
        .set    H_PAIRS,    0x4400          # 120 x 16 pair descriptors
        .set    P_TAB,      0               # table pointer
        .set    P_STRIDE,   8               # word: exact stride (reused as the selection score)
        .set    P_SHIFT,    8               # byte: log2(stride) of a merged table
        .set    P_SH1,      9               # byte: log2(stride) + 1 (row shift in bytes)
        .set    P_I,        10
        .set    P_J,        11
        .set    P_KMAX,     12
        .set    MAXPAIRS,   16              # exact mode keeps the most constraining pairs
        .set    H_HEAD,     0x5000          # 4096 dwords bucket heads
        .set    H_DBG,      0x9000          # PROFILE: 16 qwords of cycle counts, [0x9080] last tsc
        .set    H_GV,       0x9100          # exact-mode gather heuristic: up to 5 groups of 8 lanes
        .set    GV_IDXI,    0               #   8 dwords: source dword of chamber i (0 lo, 1 s>>16, 2 hi)
        .set    GV_SHI,     32              #   8 dwords: shift of chamber i in that dword
        .set    GV_IDXJ,    64
        .set    GV_SHJ,     96
        .set    GV_BASE,    128             #   8 dwords: table offset from the pool (may be negative)
        .set    GV_SLI,     160             #   8 dwords: row shift of cell i (5 for a pair, 1 for a self lane)
        .set    GV_MSKJ,    192             #   8 dwords: mask of cell j (0 for a self lane)
        .set    GV_SIZE,    224
        .set    H_GVMASK,   0x9FE0          # 8 dwords: cell mask (room for 17 groups above)
        .set    H_CID,      0x10000         # 128 x 256 bytes chamber id per cell (0xff none)
        .set    H_CIDX,     0x18000         # 128 x 256 u16 cell index within chamber
        .set    H_Q,        0x28000         # 2048 u16 BFS queue (+ slack: pushes are unconditional)
        .set    H_PAR,      0x29100         # 2048 u16 parent
        .set    H_PD,       0x2A100         # 2048 bytes letter to parent
        .set    H_TMP,      0x2B100         # 2048 u16 scratch
        .set    H_PAR0,     0x2C100         # 2048 u16 (+ slack): parent in the flood's BFS from the start
        .set    H_PD0,      0x2D200         # 2048 bytes (+ slack): letter from a cell to that parent
        .set    H_CH,       0x30000         # 16 chamber records of CH_SIZE
        .set    H_M8,       0xD0000         # 512 x 512 bytes neighbour masks
        .set    H_HTAB,     0x110000        # 65536 x 16: state qword, gen<<16 | g dword, pad
        .set    H_ARENA,    0x210000        # 65536 x 16 nodes
        .set    H_BUFA,     0x310000        # 65536 dwords
        .set    H_BUFB,     0x350000
        .set    H_CAND,     0x390000        # 8 x 65536 dwords (+ slack)
        .set    H_POOL,     0x591000        # 4 MiB of tables
        .set    POOL_SIZE,  0x400000
        .set    H_LCSM,     0x991000        # 4 x 64 B: letter masks of B's path reversed
        .set    H_LCSV,     0x991100        # 64 B: bit-parallel LCS row
        .set    H_SCNT,     0x991200        # 1025 dwords: seed counting sort
        .set    H_SEED,     0x993000        # 8192 x (idx dword, value dword)
        .set    H_SSORT,    0x9A3000        # 8192 dwords: seed indices by value
        .set    MAXSEED,    8192
        .set    BAND_MIN,   16384           # band-limit merged tables above this many states
        .set    H_FIXED,    0x9AC000        # text follows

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
        .set    C_POS,      0x6100          # 2048 dwords (pos | off << 16): attach position on the path
        .set    C_OFF,      0x6102          #   and distance to the attach point, interleaved
        .set    C_PATH,     0x8100          # 512 u16 cells of the path
        .set    C_SIGMA,    0x8500          # 512 bytes letters of the path
        .set    C_PMT,      0x8700          # 4 x 512 bytes: pred mask per letter, per position
        .set    C_SHUF,     0x8F00          # 4 x 32 bytes: vpermb index per letter (exact)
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

# ---- constant tables
        lea     rdi, [r15 + H_IDENT]            # identity u16 array
        xor     eax, eax
1:      mov     [rdi + rax*2], ax
        inc     eax
        cmp     eax, MAXCELL
        jb      1b
        # LUT8[ma*8+mb]: bit k set iff offset k=(da,db) (row-major over da,db in -1..1, no
        # centre) has da-kind in ma and db-kind in mb; kind bit 0 = stay, 1 = -1, 2 = +1
        lea     rdi, [r15 + H_LUT8]
        xor     ecx, ecx                        # ma*8+mb
2:      mov     eax, ecx
        shr     eax, 3                          # ma
        mov     edx, ecx
        and     edx, 7                          # mb
        xor     r8d, r8d                        # mask
        xor     r9d, r9d                        # k
        mov     r10d, -1                        # da
3:      mov     r11d, -1                        # db
4:      mov     esi, r10d
        or      esi, r11d
        jz      6f                              # centre: skip (no k increment)
        # kind(da): 0 -> bit0, -1 -> bit1, +1 -> bit2
        mov     esi, 1
        cmp     r10d, -1
        je      41f
        cmp     r10d, 1
        jne     42f
        mov     esi, 4
        jmp     42f
41:     mov     esi, 2
42:     test    eax, esi
        jz      5f
        mov     esi, 1
        cmp     r11d, -1
        je      43f
        cmp     r11d, 1
        jne     44f
        mov     esi, 4
        jmp     44f
43:     mov     esi, 2
44:     test    edx, esi
        jz      5f
        bts     r8d, r9d
5:      inc     r9d
6:      inc     r11d
        cmp     r11d, 1
        jle     4b
        inc     r10d
        cmp     r10d, 1
        jle     3b
        mov     [rdi + rcx], r8b
        inc     ecx
        cmp     ecx, 64
        jb      2b
        # LUTOFF[m] = offsets (da*stride+db) of the set bits of m, zero padded; CNT8[m].
        # One table per stride: 64, 128, 256 at H_LUTOFF64, 512 at H_LUTOFF.
        mov     ebx, 6                          # log2 stride
15:     lea     rdi, [r15 + H_LUTOFF64 - 6*8192]
        mov     eax, ebx
        shl     eax, 13
        add     rdi, rax
        cmp     ebx, 9
        jne     16f
        lea     rdi, [r15 + H_LUTOFF]
16:     lea     rsi, [r15 + H_CNT8]
        xor     ecx, ecx                        # m
7:      xor     r8d, r8d                        # count
        xor     r9d, r9d                        # k
        mov     r10d, -1
8:      mov     r11d, -1
9:      mov     eax, r10d
        or      eax, r11d
        jz      10f
        bt      ecx, r9d
        jnc     11f
        mov     eax, r10d
        shlx    eax, eax, ebx                   # da*stride
        add     eax, r11d
        mov     [rdi + r8*4], eax
        inc     r8d
11:     inc     r9d
10:     inc     r11d
        cmp     r11d, 1
        jle     9b
        inc     r10d
        cmp     r10d, 1
        jle     8b
        mov     [rsi + rcx], r8b
        add     rdi, 32
        inc     ecx
        cmp     ecx, 256
        jb      7b
        inc     ebx
        cmp     ebx, 9
        jbe     15b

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
        .set    FRAME,      336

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

# ---- flood every robot's chamber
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
        cmp     byte ptr [r9 + rbx], '@'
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
        call    pathinfo                        # rbx = record; needs the flood's BFS data
        test    eax, eax
        jnz     .Lerr_code
        TICK    13                              # flood: pathinfo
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
        call    heur_setup

        TICK    5                               # tables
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
# flood(rdi = record, esi = x*256+y of the robot, edx = id) -> eax error code
# Builds the chamber: cells in BFS order from the start (so the queue is just 0, 1, 2, ...),
# trans table, bbox, tree flag, goal, and each cell's BFS parent and the letter back to it.
# Then the distance of every cell to the shelter: for a tree straight from those parents
# (tree_info, which also does pathinfo's path and attach work), otherwise by a second BFS
# from the shelter whose parents and letters pathinfo uses.  Branch-free inner loop
# (cmov on wall/new, sbb counts); walls are pre-marked in H_CID.
        .macro  FLOOD_DIR cposoff, d
        lea     r8d, [rbp + \cposoff]           # neighbour position
        movzx   r10d, byte ptr [r15 + H_CID + r8]       # 0xFF unvisited, 0xFE wall, else id
        movzx   esi, word ptr [r15 + H_CIDX + r8*2]
        cmp     r10d, 0xFF
        cmove   esi, ecx                        # idx = new ? ncell : existing
        mov     word ptr [r15 + H_CIDX + r8*2], si
        mov     word ptr [rbx + C_CELLPOS + rcx*2], r8w     # (kept only when new)
        mov     word ptr [r15 + H_PAR0 + rcx*2], di
        mov     byte ptr [r15 + H_PD0 + rcx], \d ^ 1
        sbb     ecx, -1                         # CF clear only for 0xFF: ncell += new
        cmp     r10d, 0xFE
        cmove   esi, edi                        # trans = wall ? self : idx
        cmovne  r10d, r12d                      # wall keeps its mark, else this id
        mov     byte ptr [r15 + H_CID + r8], r10b
        mov     word ptr [rbx + C_TRANS + rdi*8 + \d*2], si
        sbb     r11d, -1                        # counts wall or new
        .endm

flood:
        push    rbp
        mov     rbx, rdi
        mov     r12d, edx
        mov     word ptr [rbx + C_CELLPOS], si
        mov     byte ptr [r15 + H_CID + rsi], dl
        mov     word ptr [r15 + H_CIDX + rsi*2], 0
        mov     word ptr [r15 + H_PAR0], 0
        mov     dword ptr [rbx + C_START], 0
        mov     ecx, 1                          # ncell
        xor     edi, edi                        # s
        mov     edx, -1                         # goal
        xor     r11d, r11d                      # walls + new cells
.Lfl_loop:
        cmp     edi, ecx
        jae     .Lfl_done
        movzx   ebp, word ptr [rbx + C_CELLPOS + rdi*2]  # pos
        mov     eax, ebp
        shr     eax, 8
        imul    rax, r13
        movzx   r9d, bpl
        add     r9, rax
        cmp     byte ptr [r14 + r9], 'S'
        cmove   edx, edi
        FLOOD_DIR 1, 0
        FLOOD_DIR -1, 1
        FLOOD_DIR 256, 2
        FLOOD_DIR -256, 3
        inc     edi
        cmp     ecx, MAXCELL
        ja      .Lfl_err2
        jmp     .Lfl_loop
.Lfl_done:
        pop     rbp
        TICK    11                              # flood: chamber BFS
        mov     [rbx + C_NCELL], ecx
        mov     [rbx + C_GOAL], edx
        cmp     edx, -1
        je      .Lfl_err2b
        # tree: edges (= 4*ncell - walls, walls = r11 - (ncell-1)) == 2*(ncell-1)
        lea     eax, [rcx*4 + rcx - 1]
        sub     eax, r11d
        mov     [rbx + C_EDGES], eax
        lea     edx, [rcx - 1]
        add     edx, edx
        xor     esi, esi
        cmp     eax, edx
        sete    sil
        mov     [rbx + C_TREE], esi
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
        cmp     dword ptr [rbx + C_TREE], 0
        jne     tree_info
        # distances to the shelter
        lea     rdi, [rbx + C_DIST]
        mov     eax, INF16
        rep stosw                               # rcx = ncell
        mov     esi, [rbx + C_GOAL]
        mov     word ptr [rbx + C_DIST + rsi*2], 0
        mov     word ptr [r15 + H_PAR + rsi*2], si
        mov     word ptr [r15 + H_Q], si
        mov     ecx, 1                          # qt
        xor     edx, edx                        # qh
.Lsd_loop:
        cmp     edx, ecx
        jae     .Lsd_done
        movzx   edi, word ptr [r15 + H_Q + rdx*2]
        inc     edx
        movzx   r8d, word ptr [rbx + C_DIST + rdi*2]
        inc     r8d                             # ds
        .irp    d, 0, 1, 2, 3
        movzx   esi, word ptr [rbx + C_TRANS + rdi*8 + \d*2]
        movzx   eax, word ptr [rbx + C_DIST + rsi*2]
        cmp     eax, INF16
        sete    r9b
        cmp     esi, edi
        setne   r10b
        and     r9b, r10b
        mov     r11d, eax
        test    r9b, r9b
        cmovnz  r11d, r8d
        mov     word ptr [rbx + C_DIST + rsi*2], r11w
        movzx   r10d, word ptr [r15 + H_PAR + rsi*2]
        cmovnz  r10d, edi                       # parent toward the shelter
        mov     word ptr [r15 + H_PAR + rsi*2], r10w
        movzx   r10d, byte ptr [r15 + H_PD + rsi]
        mov     eax, \d ^ 1
        cmovz   eax, r10d                       # letter that moves toward the shelter
        mov     byte ptr [r15 + H_PD + rsi], al
        mov     word ptr [r15 + H_Q + rcx*2], si
        movzx   r9d, r9b
        add     ecx, r9d
        .endr
        jmp     .Lsd_loop
.Lsd_done:
        TICK    12                              # flood: bbox + distance BFS
        xor     eax, eax
        ret
.Lfl_err2:
        pop     rbp
.Lfl_err2b:
        mov     eax, 2
        ret

# ---------------------------------------------------------------- tree_info
# Tail of flood for a tree (rbx = record, rcx = ncell): the start->shelter path is the
# shelter's chain of BFS parents; a cell off the path attaches where its parent does, one
# step further (parents come first in BFS order); dist = off + (plen-1 - pos).
tree_info:
        mov     esi, [rbx + C_GOAL]
        mov     edi, esi
        mov     edx, 1                          # plen
1:      test    edi, edi
        jz      2f
        movzx   edi, word ptr [r15 + H_PAR0 + rdi*2]
        inc     edx
        jmp     1b
2:      cmp     edx, MAXPATH
        ja      .Lti_err
        mov     [rbx + C_PLEN], edx
        mov     r9d, edx                        # plen
        lea     rdi, [rbx + C_POS]
        mov     eax, INF16                      # pos INF, off 0
        rep stosd
        lea     ecx, [r9 - 1]                   # p
        mov     byte ptr [rbx + C_SIGMA + rcx], 0
3:      mov     word ptr [rbx + C_PATH + rcx*2], si
        mov     dword ptr [rbx + C_POS + rsi*4], ecx
        test    ecx, ecx
        jz      4f
        movzx   eax, byte ptr [r15 + H_PD0 + rsi]
        xor     eax, 1                          # parent -> cell
        mov     byte ptr [rbx + C_SIGMA + rcx - 1], al
        movzx   esi, word ptr [r15 + H_PAR0 + rsi*2]
        dec     ecx
        jmp     3b
4:      mov     ecx, [rbx + C_NCELL]
        dec     r9d                             # plen-1
        xor     edx, edx
5:      mov     eax, [rbx + C_POS + rdx*4]
        movzx   esi, word ptr [r15 + H_PAR0 + rdx*2]
        mov     edi, [rbx + C_POS + rsi*4]
        add     edi, 0x10000                    # parent's attach point, one step further
        cmp     ax, INF16
        cmove   eax, edi
        mov     [rbx + C_POS + rdx*4], eax
        mov     edi, eax
        shr     edi, 16
        add     edi, r9d
        movzx   eax, ax
        sub     edi, eax                        # off + plen-1 - pos
        mov     word ptr [rbx + C_DIST + rdx*2], di
        inc     edx
        cmp     edx, ecx
        jb      5b
        TICK    12                              # flood: distances
        xor     eax, eax
        ret
.Lti_err:
        mov     eax, 2
        ret

# ---------------------------------------------------------------- pathinfo
# pathinfo(rbx = record) -> eax.  Start->shelter path, attach position/offset of every
# cell, and the per-letter predecessor masks of the collapsed automaton.  Called right
# after flood, while its BFS order, parents and letters are still in H_Q, H_PAR, H_PD.
pathinfo:
        cmp     dword ptr [rbx + C_TREE], 0
        jne     .Lpi_pmt                        # tree_info did path, pos and off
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
        mov     eax, INF16                      # pos INF, off 0
        rep stosd
        pop     rcx
        xor     edx, edx
3:      movzx   esi, word ptr [rbx + C_PATH + rdx*2]
        mov     word ptr [rbx + C_POS + rsi*4], dx
        mov     word ptr [rbx + C_OFF + rsi*4], 0
        inc     edx
        cmp     edx, ecx
        jb      3b
        mov     ecx, [rbx + C_NCELL]
        xor     edx, edx
4:      movzx   edi, word ptr [r15 + H_Q + rdx*2]       # c
        movzx   esi, word ptr [r15 + H_PAR + rdi*2]     # parent (already done)
        movzx   eax, word ptr [rbx + C_POS + rdi*4]
        movzx   r8d, word ptr [rbx + C_POS + rsi*4]
        movzx   r9d, word ptr [rbx + C_OFF + rsi*4]
        inc     r9d
        xor     r10d, r10d
        cmp     eax, INF16
        cmove   eax, r8d                        # off the path: attach where the parent does
        cmove   r10d, r9d
        mov     word ptr [rbx + C_POS + rdi*4], ax
        mov     word ptr [rbx + C_OFF + rdi*4], r10w
        inc     edx
        cmp     edx, ecx
        jb      4b
        # predecessor masks of the collapsed automaton, transposed per letter
.Lpi_pmt:
        mov     ecx, [rbx + C_PLEN]
        xor     edx, edx                        # p
.Lpm_loop:
        movzx   edi, word ptr [rbx + C_PATH + rdx*2]    # v
        xor     r8d, r8d                                # branch
        .irp    d, 0, 1, 2, 3
        movzx   esi, word ptr [rbx + C_TRANS + rdi*8 + \d*2]
        cmp     esi, edi
        setne   al
        movzx   r9d, word ptr [rbx + C_POS + rsi*4]
        cmp     r9d, edx
        sete    r9b
        and     al, r9b
        or      r8b, al
        .endr
        .irp    d, 0, 1, 2, 3
        movzx   esi, word ptr [rbx + C_TRANS + rdi*8 + \d*2]
        cmp     esi, edi
        sete    al
        or      al, r8b                                 # bit0: stay
        movzx   eax, al
        xor     r9d, r9d
        test    edx, edx
        jz      71f
        cmp     byte ptr [rbx + C_SIGMA + rdx - 1], \d
        sete    r9b
71:     lea     eax, [rax + r9*2]                       # bit1: from p-1
        xor     r9d, r9d
        lea     r10d, [rdx + 1]
        cmp     r10d, ecx
        jae     72f
        cmp     byte ptr [rbx + C_SIGMA + rdx], \d ^ 1
        sete    r9b
72:     lea     eax, [rax + r9*4]                       # bit2: from p+1
        mov     byte ptr [rbx + C_PMT + \d*512 + rdx], al
        .endr
        inc     edx
        cmp     edx, ecx
        jb      .Lpm_loop
        xor     eax, eax
        ret
.Lpi_err:
        mov     eax, 2
        ret

# ---------------------------------------------------------------- shufsel
# shufsel(rbx = record): per letter the vpermb index of every column: the column the
# letter leads to (a padding column reads itself, which stays unreached).
shufsel:
        mov     ecx, [rbx + C_NCELL]
        .irp    d, 0, 1, 2, 3
        xor     edx, edx
1:      mov     eax, edx                        # padding
        cmp     edx, ecx
        jae     2f
        movzx   eax, word ptr [rbx + C_TRANS + rdx*8 + \d*2]
2:      mov     byte ptr [rbx + C_SHUF + \d*32 + rdx], al
        inc     edx
        cmp     edx, 32
        jb      1b
        .endr
        ret

# ---------------------------------------------------------------- sweep_table
# sweep_table(rdi = A (rows, <= 32 cells), rsi = B (columns), rdx = pair) -> eax
# Exact joint distance table D[a][b] (u8, stride 32) by layered sweeps: layer k marks
# every unreached state whose successor under some letter has value k.  The successor
# row of row a under letter d is row trans_A[a][d]; within it the columns are permuted
# by one AVX-512 VBMI vpermb with B's column map (AVX2 needed two vpermq, two vpshufb and
# a blend for a 32-byte cross-lane byte permute).
        .macro  SW_LETTER d, shuf
        movzx   eax, word ptr [rbx + C_TRANS + r8*8 + \d*2]
        shl     eax, 5
        vpermb  ymm8, \shuf, [rdi + rax]        # successor row, columns permuted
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
        vpxor   ymm3, ymm3, ymm3                # changed
        xor     r8d, r8d                        # a
        mov     r10d, [rbx + C_NCELL]
.Lsw_row:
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
        vpor    ymm3, ymm3, ymm6
        inc     r8d
        cmp     r8d, r10d
        jb      .Lsw_row
        inc     ecx
        cmp     ecx, 254
        jae     .Lsw_err6
        cmp     byte ptr [rdi + r9], 0xFF
        jne     .Lsw_found
        vptest  ymm3, ymm3
        jnz     .Lsw_layer
        mov     ecx, 0xFFFE                     # complete: unreached states are unreachable
.Lsw_found:
        mov     [r13 + 12], ecx                 # kmax
        # unreached -> kmax+1 in place, so lookups need no test (a complete table keeps
        # 0xFF for the unreachable states: still a valid bound)
        cmp     ecx, 0xFFFE
        je      1f
        lea     eax, [rcx + 1]
        vmovd   xmm1, eax
        vpbroadcastb ymm1, xmm1
        .irp    r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        vmovdqu ymm0, [rdi + \r*32]
        vpcmpeqb ymm2, ymm0, ymm15
        vpblendvb ymm0, ymm0, ymm1, ymm2
        vmovdqu [rdi + \r*32], ymm0
        .endr
1:      xor     eax, eax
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
# Joint distance over (position on A's path, position on B's path), u16, with a power of
# two row stride (the smallest >= n2, at least 64) so small tables stay in L1.
# M8[p1][p2] = OR over letters of LUT8[predmask_A(p1,d)][predmask_B(p2,d)]: the set of
# neighbour offsets (da,db) from which this state is reached.  Then a layered backward
# BFS: phase 1 writes the candidates of every frontier state (8 at once, the table gives
# the offsets); phase 2 keeps the unreached ones with cmov, no branches on data.
# Large tables are band-limited: only states within W of the diagonal are searched.  The
# ring of out-of-band cells next to the band is seeded with the shortest common
# supersequence length of the two remaining paths (a lower bound, from a bit-parallel
# LCS), so in-band values stay lower bounds; the rest of the row is 0xFFFE (= no bound).
        .set    M_A,     -8
        .set    M_B,     -16
        .set    M_PAIR,  -24
        .set    M_D,     -32
        .set    M_N1,    -40
        .set    M_N2,    -44
        .set    M_WD,    -48                    # band half-width * (n1-1); -1 = no band
        .set    M_NSEED, -52
        .set    M_E,     -56                    # ring thickness
        .set    M_GOAL,  -60
        .set    M_LOG,   -64                    # log2 stride
        .set    M_S,     -128                   # 8 qwords: V + U
        .set    M_U,     -192                   # 8 qwords: V & M
merged_table:
        push    rbp
        push    rbx
        push    r12
        push    r13
        push    r14
        mov     rbp, rsp
        sub     rsp, 192
        mov     [rbp + M_A], rdi
        mov     [rbp + M_B], rsi
        mov     [rbp + M_PAIR], rdx
        mov     rbx, rdi                        # A
        mov     r12, rsi                        # B
        cmp     dword ptr [rbx + C_TREE], 0
        je      .Lmt_err5
        cmp     dword ptr [r12 + C_TREE], 0
        je      .Lmt_err5
        mov     ecx, [rbx + C_PLEN]             # n1
        mov     edx, [r12 + C_PLEN]             # n2
        mov     [rbp + M_N1], ecx
        mov     [rbp + M_N2], edx
        # stride = smallest power of two >= n2, at least 64
        mov     r8d, 6
        mov     eax, 64
1:      cmp     eax, edx
        jae     2f
        inc     r8d
        add     eax, eax
        jmp     1b
2:      mov     [rbp + M_LOG], r8d
        mov     rax, [r15 + H_POOLUSED]
        mov     rsi, rcx
        lea     r9d, [r8 + 1]
        shlx    rsi, rsi, r9                    # n1 * stride * 2 bytes
        add     rsi, rax
        cmp     rsi, POOL_SIZE
        ja      .Lmt_err4
        mov     [r15 + H_POOLUSED], rsi
        lea     rdi, [r15 + H_POOL + rax]       # D
        mov     [rbp + M_D], rdi
        mov     rax, [rbp + M_PAIR]
        mov     [rax + P_TAB], rdi
        mov     byte ptr [rax + P_SHIFT], r8b
        lea     eax, [rcx - 1]
        shlx    eax, eax, r8d
        lea     eax, [rax + rdx - 1]
        mov     [rbp + M_GOAL], eax             # goal index
        # ---- M8
        xor     r8d, r8d                        # p1
.Lm8_row:
        movzx   eax, byte ptr [rbx + C_PMT + r8]
        vpbroadcastq zmm0, qword ptr [r15 + H_LUT8 + rax*8]
        movzx   eax, byte ptr [rbx + C_PMT + 512 + r8]
        vpbroadcastq zmm1, qword ptr [r15 + H_LUT8 + rax*8]
        movzx   eax, byte ptr [rbx + C_PMT + 1024 + r8]
        vpbroadcastq zmm2, qword ptr [r15 + H_LUT8 + rax*8]
        movzx   eax, byte ptr [rbx + C_PMT + 1536 + r8]
        vpbroadcastq zmm3, qword ptr [r15 + H_LUT8 + rax*8]
        mov     r9d, [rbp + M_LOG]
        shlx    r9, r8, r9
        lea     r9, [r15 + H_M8 + r9]           # M8 row
        xor     r10d, r10d                      # b, 64 columns per round (stride >= 64)
1:      vpshufb zmm4, zmm0, [r12 + C_PMT + r10]
        vpshufb zmm5, zmm1, [r12 + C_PMT + 512 + r10]
        vpshufb zmm6, zmm2, [r12 + C_PMT + 1024 + r10]
        vpternlogd zmm4, zmm5, zmm6, 0xFE       # a | b | c
        vpshufb zmm5, zmm3, [r12 + C_PMT + 1536 + r10]
        vpord   zmm4, zmm4, zmm5
        vmovdqu64 [r9 + r10], zmm4
        add     r10d, 64
        cmp     r10d, edx
        jb      1b
        inc     r8d
        cmp     r8d, ecx
        jb      .Lm8_row
        # ---- band parameters
        mov     dword ptr [rbp + M_WD], -1
        mov     dword ptr [rbp + M_NSEED], 0
        mov     eax, ecx
        imul    eax, edx
        cmp     eax, BAND_MIN
        jbe     .Lband_set
        mov     eax, ecx
        mov     esi, edx
        cmp     eax, esi
        jae     1f
        xchg    eax, esi
1:      lea     r8d, [rsi*4]                    # eax = max, esi = min
        cmp     eax, r8d
        ja      .Lband_set                      # too elongated for a diagonal band
        imul    eax, eax, 3
        xor     edx, edx
        mov     r8d, 8
        div     r8d                             # W = 3*max/8
        mov     r8d, [rbp + M_N1]
        dec     r8d                             # q = n1-1
        imul    eax, r8d
        mov     [rbp + M_WD], eax
        mov     eax, [rbp + M_N2]
        dec     eax
        lea     eax, [rax + r8 - 1]
        xor     edx, edx
        div     r8d
        inc     eax                             # E = 1 + ceil((n2-1)/(n1-1))
        mov     [rbp + M_E], eax
        # letter masks of B's path reversed: bit j of M[d] <=> sigma2[m2-1-j] == d
        vpxor   ymm0, ymm0, ymm0
        .irp    o, 0, 32, 64, 96, 128, 160, 192, 224
        vmovdqu [r15 + H_LCSM + \o], ymm0
        .endr
        mov     ecx, [rbp + M_N2]
        dec     ecx                             # m2
        xor     r9d, r9d                        # j
1:      lea     eax, [rcx - 1]
        sub     eax, r9d
        movzx   eax, byte ptr [r12 + C_SIGMA + rax]
        shl     eax, 6
        lea     rax, [r15 + H_LCSM + rax]
        bts     qword ptr [rax], r9
        inc     r9d
        cmp     r9d, ecx
        jb      1b
        vpcmpeqb ymm0, ymm0, ymm0
        vmovdqu [r15 + H_LCSV], ymm0
        vmovdqu [r15 + H_LCSV + 32], ymm0
.Lband_set:
        # ---- rows p1 = n1-1 .. 0: LCS row, band fill, ring seeds
        mov     r13d, [rbp + M_N1]
        dec     r13d
.Lmt_row:
        mov     rdi, [rbp + M_D]
        mov     rax, r13
        mov     ecx, [rbp + M_LOG]
        inc     ecx
        shlx    rax, rax, rcx
        add     rdi, rax                        # row
        cmp     dword ptr [rbp + M_WD], -1
        jne     .Lmt_band_row
        # no band: whole row INF
        push    rdi
        mov     ecx, [rbp + M_LOG]
        mov     eax, 1
        shlx    ecx, eax, ecx
        mov     eax, INF16
        rep stosw
        pop     rdi
        jmp     .Lmt_row_next
.Lmt_band_row:
        mov     eax, [rbp + M_N1]
        dec     eax
        cmp     r13d, eax
        je      2f                              # first row: V = all ones
        # LCS step with letter sigma1[p1]
        movzx   eax, byte ptr [rbx + C_SIGMA + r13]
        shl     eax, 6
        lea     r8, [r15 + H_LCSM + rax]
        lea     r9, [r15 + H_LCSV]
        .irp    w, 0, 1, 2, 3, 4, 5, 6, 7
        mov     rax, [r9 + \w*8]
        and     rax, [r8 + \w*8]
        mov     [rbp + M_U + \w*8], rax
        .endr
        mov     rax, [r9]
        add     rax, [rbp + M_U]
        mov     [rbp + M_S], rax
        .irp    w, 1, 2, 3, 4, 5, 6, 7
        mov     rax, [r9 + \w*8]
        adc     rax, [rbp + M_U + \w*8]
        mov     [rbp + M_S + \w*8], rax
        .endr
        .irp    w, 0, 1, 2, 3, 4, 5, 6, 7
        mov     rax, [r9 + \w*8]
        xor     rax, [rbp + M_U + \w*8]
        or      rax, [rbp + M_S + \w*8]
        mov     [r9 + \w*8], rax
        .endr
2:      # lo = max(0, ceil((p1*(n2-1) - Wd) / q)), hi = min(n2-1, (p1*(n2-1) + Wd) / q)
        mov     r8d, [rbp + M_N1]
        dec     r8d                             # q
        mov     r10d, [rbp + M_N2]
        dec     r10d                            # n2-1
        mov     eax, r13d
        imul    eax, r10d                       # x
        xor     r11d, r11d                      # lo
        mov     esi, eax
        sub     esi, [rbp + M_WD]               # x - Wd
        jle     3f
        lea     eax, [rsi + r8 - 1]
        xor     edx, edx
        div     r8d
        mov     r11d, eax
3:      mov     eax, r13d
        imul    eax, r10d
        add     eax, [rbp + M_WD]
        xor     edx, edx
        div     r8d
        cmp     eax, r10d
        cmova   eax, r10d
        mov     r12d, eax                       # hi
        # row = 0xFFFE, then [lo, hi] = INF
        push    rdi
        mov     ecx, [rbp + M_LOG]
        mov     eax, 1
        shlx    ecx, eax, ecx
        mov     eax, 0xFFFE
        rep stosw
        pop     rdi
        push    rdi
        lea     rdi, [rdi + r11*2]
        mov     ecx, r12d
        sub     ecx, r11d
        inc     ecx
        mov     eax, INF16
        rep stosw
        pop     rdi
        # seeds left of the band: p2 in [max(0, lo-E), lo-1]
        mov     r9d, r11d
        sub     r9d, [rbp + M_E]
        xor     eax, eax
        cmp     r9d, eax
        cmovl   r9d, eax
        lea     ecx, [r11 - 1]
        call    .Lmt_seeds                      # p2 in [r9, rcx]
        # seeds right of the band: p2 in [hi+1, min(n2-1, hi+E)]
        lea     r9d, [r12 + 1]
        mov     ecx, r12d
        add     ecx, [rbp + M_E]
        cmp     ecx, r10d
        cmova   ecx, r10d
        call    .Lmt_seeds
        mov     r12, [rbp + M_B]
.Lmt_row_next:
        dec     r13d
        jns     .Lmt_row
        # ---- counting sort of the seeds by value
        mov     r14d, [rbp + M_NSEED]
        test    r14d, r14d
        jz      .Lmt_bfs
        lea     rdi, [r15 + H_SCNT]
        mov     ecx, 1025
        xor     eax, eax
        rep stosd
        xor     esi, esi
1:      mov     eax, [r15 + H_SEED + rsi*8 + 4]
        inc     dword ptr [r15 + H_SCNT + rax*4 + 4]
        inc     esi
        cmp     esi, r14d
        jb      1b
        xor     esi, esi
        xor     eax, eax
2:      add     eax, [r15 + H_SCNT + rsi*4]
        mov     [r15 + H_SCNT + rsi*4], eax     # SCNT[v] = number of seeds with value < v
        inc     esi
        cmp     esi, 1025
        jb      2b
        xor     esi, esi
3:      mov     eax, [r15 + H_SEED + rsi*8 + 4]
        mov     edx, [r15 + H_SCNT + rax*4]
        inc     dword ptr [r15 + H_SCNT + rax*4]   # afterwards SCNT[v] = number with value <= v
        mov     ecx, [r15 + H_SEED + rsi*8]
        mov     [r15 + H_SSORT + rdx*4], ecx
        inc     esi
        cmp     esi, r14d
        jb      3b
.Lmt_bfs:
        TICK    8                               # merged: setup (M8, fill, seeds)
        mov     rdi, [rbp + M_D]
        mov     eax, [rbp + M_GOAL]
        mov     word ptr [rdi + rax*2], 0
        mov     [r15 + H_BUFA], eax
        mov     r8d, 1                          # ncur
        lea     r9, [r15 + H_BUFA]              # cur
        lea     r10, [r15 + H_BUFB]             # nxt
        mov     ecx, 1                          # layer
        lea     r11, [r15 + H_CAND]
        xor     r14d, r14d                      # next seed (sorted) to inject
        mov     eax, [rbp + M_LOG]
        shl     eax, 13
        lea     r13, [r15 + H_LUTOFF64 - 6*8192]
        add     r13, rax                        # LUTOFF for this stride
        cmp     dword ptr [rbp + M_LOG], 9
        jne     .Lmt_layer
        lea     r13, [r15 + H_LUTOFF]
.Lmt_layer:
        # inject the seeds whose value is layer-1
        cmp     r14d, [rbp + M_NSEED]
        jae     1f
        lea     eax, [rcx - 1]
        cmp     eax, 1024
        jae     1f
        mov     esi, [r15 + H_SCNT + rax*4]     # end of the seeds with value layer-1
2:      cmp     r14d, esi
        jae     1f
        mov     eax, [r15 + H_SSORT + r14*4]
        mov     [r9 + r8*4], eax
        inc     r8d
        inc     r14d
        jmp     2b
1:      test    r8d, r8d
        jnz     .Lmt_expand
        cmp     r14d, [rbp + M_NSEED]
        jae     .Lmt_complete                   # nothing left anywhere
        jmp     .Lmt_advance                    # empty layer, seeds still to come
.Lmt_expand:
        # phase 1: candidates
        xor     edx, edx                        # nc
        xor     esi, esi                        # i
1:      mov     eax, [r9 + rsi*4]               # s
        vpbroadcastd ymm0, [r9 + rsi*4]
        movzx   ebx, byte ptr [r15 + H_M8 + rax]
        popcnt  r12d, ebx
        shl     ebx, 5
        vpaddd  ymm0, ymm0, [r13 + rbx]
        vmovdqu [r11 + rdx*4], ymm0
        add     edx, r12d
        inc     esi
        cmp     esi, r8d
        jb      1b
        TICK    9                               # merged: phase 1
#ifdef PROFILE
        add     [r15 + H_DBG + 0x90], rdx       # candidates
#endif
        # phase 2: keep the unreached (cmov, no branches on data), four candidates per
        # round; the list is padded with the goal, whose value 0 is rewritten unchanged
        # and never counted.  CF of the compare is clear only for INF: sbb -1 counts it.
        xor     r8d, r8d                        # nn
        test    edx, edx
        jz      3f
        mov     eax, [rbp + M_GOAL]
        mov     [r11 + rdx*4], eax
        mov     [r11 + rdx*4 + 4], eax
        mov     [r11 + rdx*4 + 8], eax
        add     edx, 3
        and     edx, -4
        lea     r12, [r11 + rdx*4]              # end
        neg     rdx
        .macro  MT_KEEP o
        mov     eax, [r12 + rdx*4 + \o]          # c
        movzx   ebx, word ptr [rdi + rax*2]
        cmp     ebx, INF16
        cmovae  ebx, ecx
        mov     word ptr [rdi + rax*2], bx
        mov     [r10 + r8*4], eax
        sbb     r8d, -1
        .endm
2:      MT_KEEP 0
        MT_KEEP 4
        MT_KEEP 8
        MT_KEEP 12
        add     rdx, 4
        jnz     2b
3:      TICK    10                              # merged: phase 2
#ifdef PROFILE
        add     [r15 + H_DBG + 0x98], r8        # new states
#endif
        cmp     word ptr [rdi], INF16
        jne     .Lmt_found
        cmp     r8d, 65536
        ja      .Lmt_err6
        xchg    r9, r10
.Lmt_advance:
        inc     ecx
        cmp     ecx, 0xFFFE
        jae     .Lmt_err6
        jmp     .Lmt_layer
.Lmt_complete:
        mov     ecx, 0xFFFE
.Lmt_found:
        mov     rax, [rbp + M_PAIR]
        mov     [rax + P_KMAX], ecx
        mov     edx, [rbp + M_LOG]
        inc     edx
        mov     [rax + P_SH1], dl
        # in place: INF -> kmax+1, out of band (0xFFFE) -> 0, so lookups need no tests
        lea     eax, [rcx + 1]
        vmovd   xmm1, eax
        vpbroadcastw ymm1, xmm1
        vpcmpeqw ymm2, ymm2, ymm2               # INF
        vpaddw  ymm3, ymm2, ymm2                # 0xFFFE
        mov     rdi, [rbp + M_D]
        mov     eax, [rbp + M_N1]
        mov     edx, [rbp + M_LOG]
        shlx    eax, eax, edx
        lea     rsi, [rdi + rax*2]              # end
1:      vmovdqu ymm0, [rdi]
        vpcmpeqw ymm4, ymm0, ymm2
        vpcmpeqw ymm5, ymm0, ymm3
        vpblendvb ymm0, ymm0, ymm1, ymm4
        vpandn  ymm0, ymm5, ymm0
        vmovdqu [rdi], ymm0
        add     rdi, 32
        cmp     rdi, rsi
        jb      1b
        xor     eax, eax
.Lmt_ret:
        mov     rsp, rbp
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        pop     rbp
        ret
.Lmt_err4:
        mov     eax, 4
        jmp     .Lmt_ret
.Lmt_err5:
        mov     eax, 5
        jmp     .Lmt_ret
.Lmt_err6:
        mov     eax, 6
        jmp     .Lmt_ret
# seeds for p2 in [r9, ecx] of row r13 (rdi = row): value = (n1-1-p1) + popcount of the
# low (n2-1-p2) bits of V  (= SCS of the remaining paths).  Clobbers rax, rdx, rsi, r8, r9, r12.
.Lmt_seeds:
        cmp     r9d, ecx
        jg      .Lmt_seeds_ret
        mov     esi, r10d
        sub     esi, r9d                        # j = n2-1-p2
        mov     r12d, esi
        shr     r12d, 6                         # full words
        xor     edx, edx                        # popcount
        xor     eax, eax
1:      cmp     eax, r12d
        jae     2f
        popcnt  r8, qword ptr [r15 + H_LCSV + rax*8]
        add     edx, r8d
        inc     eax
        jmp     1b
2:      and     esi, 63
        bzhi    rax, [r15 + H_LCSV + r12*8], rsi
        popcnt  rax, rax
        add     edx, eax
        mov     eax, [rbp + M_N1]
        dec     eax
        sub     eax, r13d
        add     edx, eax                        # value
        mov     esi, [rbp + M_NSEED]
        cmp     esi, MAXSEED
        jae     .Lmt_seeds_full
        mov     eax, [rbp + M_LOG]
        shlx    eax, r13d, eax
        add     eax, r9d                        # index
        mov     [r15 + H_SEED + rsi*8], eax
        mov     [r15 + H_SEED + rsi*8 + 4], edx
        inc     dword ptr [rbp + M_NSEED]
        mov     word ptr [rdi + r9*2], dx
        inc     r9d
        jmp     .Lmt_seeds
.Lmt_seeds_ret:
        ret
.Lmt_seeds_full:
        add     rsp, 8                          # drop the return address
        jmp     .Lmt_err6

# ---------------------------------------------------------------- heur
# heur(rdi = packed state) -> eax = h, >= 0xFFFF means the state cannot reach the goal.
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11; uses solve's frame (rbp) for pos/off.
# The generic version; heur_setup picks a faster one when the maze allows it.  The table
# builders leave final values in place (unreached = kmax+1, out of band = 0).
heur:
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        xor     r11d, r11d                      # h
        xor     ecx, ecx                        # i
        xor     edx, edx                        # shift
        cmp     dword ptr [r15 + H_MODE], 0
        jne     .Lh_merged
.Lh_ex_i:
        mov     rsi, [r15 + H_CP + rcx*8]
        shrx    rax, rdi, rdx
        and     rax, r9                         # cell
        mov     [rbp + L_POS + rcx*4], eax
        movzx   eax, word ptr [rsi + C_DIST + rax*2]
        cmp     eax, r11d
        cmova   r11d, eax
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      .Lh_ex_i
        lea     r10, [r15 + H_PAIRS]
        mov     ecx, [r15 + H_NPAIRS]
        shl     ecx, 4
        add     rcx, r10                        # end
.Lh_ex_p:
        movzx   eax, byte ptr [r10 + P_I]
        movzx   edx, byte ptr [r10 + P_J]
        mov     esi, [rbp + L_POS + rax*4]
        shl     esi, 5
        add     esi, [rbp + L_POS + rdx*4]
        mov     rdi, [r10 + P_TAB]
        movzx   eax, byte ptr [rdi + rsi]
        cmp     eax, r11d
        cmova   r11d, eax
        add     r10, 16
        cmp     r10, rcx
        jb      .Lh_ex_p
        mov     eax, r11d
        ret
.Lh_merged:
        mov     rsi, [r15 + H_CP + rcx*8]
        shrx    rax, rdi, rdx
        and     rax, r9                         # cell
        movzx   r10d, word ptr [rsi + C_POS + rax*4]
        mov     [rbp + L_POS + rcx*4], r10d
        movzx   r10d, word ptr [rsi + C_OFF + rax*4]
        mov     [rbp + L_OFF + rcx*4], r10d
        movzx   eax, word ptr [rsi + C_DIST + rax*2]
        cmp     eax, r11d
        cmova   r11d, eax
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      .Lh_merged
        lea     r10, [r15 + H_PAIRS]
        mov     ecx, [r15 + H_NPAIRS]
        shl     ecx, 4
        add     rcx, r10                        # end
.Lh_m_p:
        movzx   eax, byte ptr [r10 + P_I]
        movzx   edx, byte ptr [r10 + P_J]
        mov     esi, [rbp + L_POS + rax*4]
        movzx   edi, byte ptr [r10 + P_SH1]
        shlx    esi, esi, edi                   # pos_i * stride * 2 bytes
        mov     edi, [rbp + L_POS + rdx*4]
        lea     rsi, [rsi + rdi*2]
        mov     rdi, [r10 + P_TAB]
        movzx   esi, word ptr [rdi + rsi]       # (out of band reads 0: no bound)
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

# ---------------------------------------------------------------- heur_setup
# heur_setup(): H_HFN = the heuristic for this maze.
#   exact mode -> heur_xg: one gather lane per pair, plus a "self" lane reading the own
#     distance (u16 array) of every chamber that is in no pair; merged mode with 2 or 3
#     chambers -> heur_m2 / heur_m3; otherwise the generic heur.
heur_setup:
        lea     rax, [rip + heur]
        mov     [r15 + H_HFN], rax
        mov     ecx, [r15 + H_NCH]
        cmp     dword ptr [r15 + H_MODE], 0
        jne     .Lhs_merged
        mov     r8d, [r15 + H_BITS]
        xor     r9d, r9d                        # lane
        xor     r11d, r11d                      # covered chambers
        # pair lanes
        xor     r10d, r10d
1:      cmp     r10d, [r15 + H_NPAIRS]
        jae     2f
        push    r10
        shl     r10d, 4
        lea     r10, [r15 + H_PAIRS + r10]
        movzx   eax, byte ptr [r10 + P_I]
        movzx   ecx, byte ptr [r10 + P_J]
        bts     r11d, eax
        bts     r11d, ecx
        mov     rdx, [r10 + P_TAB]
        sub     rdx, r15
        sub     rdx, H_POOL
        mov     esi, 5
        mov     edi, [r15 + H_BMASK]
        call    .Lhs_lane
        pop     r10
        inc     r10d
        jmp     1b
        # self lanes for the chambers in no pair: base = C_DIST of the chamber, cell * 2
2:      xor     r10d, r10d
3:      cmp     r10d, [r15 + H_NCH]
        jae     4f
        bt      r11d, r10d
        jc      31f
        mov     eax, r10d
        mov     ecx, r10d
        mov     rdx, [r15 + H_CP + r10*8]
        add     rdx, C_DIST
        sub     rdx, r15
        sub     rdx, H_POOL
        mov     esi, 1
        xor     edi, edi
        call    .Lhs_lane
31:     inc     r10d
        jmp     3b
        # pad to a whole group with copies of lane 0
4:      test    r9d, 7
        jz      5f
        mov     eax, r9d
        and     eax, 7
        lea     rdx, [r15 + H_GV + rax*4]
        mov     eax, r9d
        shr     eax, 3
        imul    eax, eax, GV_SIZE
        add     rdx, rax                        # lane slot
        .irp    f, GV_IDXI, GV_SHI, GV_IDXJ, GV_SHJ, GV_BASE, GV_SLI, GV_MSKJ
        mov     eax, [r15 + H_GV + \f]
        mov     [rdx + \f], eax
        .endr
        inc     r9d
        jmp     4b
5:      shr     r9d, 3
        mov     [r15 + H_NGRP], r9d
        vpbroadcastd ymm0, [r15 + H_BMASK]
        vmovdqu [r15 + H_GVMASK], ymm0
        lea     rax, [rip + heur_xg]
        mov     [r15 + H_HFN], rax
        ret
.Lhs_merged:
        lea     rax, [rip + heur_m2]
        cmp     ecx, 2
        je      6f
        lea     rax, [rip + heur_m3]
        cmp     ecx, 3
        jne     7f
6:      mov     [r15 + H_HFN], rax
7:      ret
# lane r9d (then incremented): chambers eax (row side) and ecx, base edx, row shift esi,
# column mask edi; r8d = bits per chamber.  Clobbers rax, rcx, rdx, rsi, rdi.
.Lhs_lane:
        push    rbx
        push    rdx
        mov     ebx, r9d
        and     ebx, 7
        mov     edx, r9d
        shr     edx, 3
        imul    edx, edx, GV_SIZE
        lea     rbx, [rdx + rbx*4]
        lea     rbx, [r15 + H_GV + rbx]         # lane slot
        pop     rdx
        mov     [rbx + GV_BASE], edx
        mov     [rbx + GV_SLI], esi
        mov     [rbx + GV_MSKJ], edi
        push    rcx
        call    .Lhs_field
        mov     [rbx + GV_IDXI], eax
        mov     [rbx + GV_SHI], edx
        pop     rax
        call    .Lhs_field
        mov     [rbx + GV_IDXJ], eax
        mov     [rbx + GV_SHJ], edx
        inc     r9d
        pop     rbx
        ret
# chamber eax -> eax = source dword (0: bits 0-31, 1: bits 16-47, 2: bits 32-63), edx =
# shift within it; r8d = bits per chamber
.Lhs_field:
        imul    eax, r8d                        # b
        lea     edx, [rax + r8]
        cmp     edx, 32
        jbe     9f
        cmp     eax, 32
        jae     8f
        lea     edx, [rax - 16]
        mov     eax, 1
        ret
8:      lea     edx, [rax - 32]
        mov     eax, 2
        ret
9:      mov     edx, eax
        xor     eax, eax
        ret

# ---------------------------------------------------------------- heur_xg
# Exact mode: h = max over the lanes of D_p[cell_i][cell_j] (self lanes: dist[cell]), eight
# lanes per vpgatherdd.  The cells come out of the state with one vpermd (picking the
# dword that holds each field) and one vpsrlvd per side.  Clobbers rax, r8, ymm0-ymm6.
heur_xg:
        vmovq   xmm0, rdi
        vpsrlq  xmm1, xmm0, 16
        vpunpckldq xmm0, xmm0, xmm1             # dwords: s, s >> 16, s >> 32, -
        vmovdqu ymm5, [r15 + H_GVMASK]
        vpxor   xmm4, xmm4, xmm4                # max
        lea     r8, [r15 + H_POOL]
        mov     eax, [r15 + H_NGRP]
        lea     rdi, [r15 + H_GV]
1:      vmovdqu ymm1, [rdi + GV_IDXI]
        vpermd  ymm1, ymm1, ymm0
        vpsrlvd ymm1, ymm1, [rdi + GV_SHI]
        vpand   ymm1, ymm1, ymm5                # cell i
        vmovdqu ymm2, [rdi + GV_IDXJ]
        vpermd  ymm2, ymm2, ymm0
        vpsrlvd ymm2, ymm2, [rdi + GV_SHJ]
        vpand   ymm2, ymm2, [rdi + GV_MSKJ]     # cell j (0 in a self lane)
        vpsllvd ymm1, ymm1, [rdi + GV_SLI]      # row (u16 index in a self lane)
        vpaddd  ymm1, ymm1, ymm2
        vpaddd  ymm1, ymm1, [rdi + GV_BASE]
        vpcmpeqd ymm3, ymm3, ymm3
        vpxor   xmm2, xmm2, xmm2
        vpgatherdd ymm2, [r8 + ymm1], ymm3      # the byte and the three after it
        vpslld  ymm2, ymm2, 24
        vpmaxud ymm4, ymm4, ymm2                # (max of the bytes, kept in the top byte)
        add     rdi, GV_SIZE
        dec     eax
        jnz     1b
        vextracti128 xmm1, ymm4, 1
        vpmaxud xmm4, xmm4, xmm1
        vpshufd xmm1, xmm4, 0x4E
        vpmaxud xmm4, xmm4, xmm1
        vpshufd xmm1, xmm4, 0xB1
        vpmaxud xmm4, xmm4, xmm1
        vmovd   eax, xmm4
        shr     eax, 24
        mov     edi, 0xFFFF
        cmp     eax, 0xFF                       # unreachable (complete table)
        cmove   eax, edi
        ret

# ---------------------------------------------------------------- heur_m2 / heur_m3
# Merged mode with two or three chambers, everything in registers.  Pairs are in
# descriptor order (0,1), (0,2), (1,2).  Value = D[pos_i][pos_j] + min(off_i, off_j).
        .macro  MPAIR pi, piw, pj, pjw, k
        movzx   eax, \piw
        movzx   edx, byte ptr [r15 + H_PAIRS + \k*16 + P_SH1]
        shlx    eax, eax, edx
        movzx   edx, \pjw
        lea     rax, [rax + rdx*2]
        add     rax, [r15 + H_PAIRS + \k*16 + P_TAB]
        movzx   eax, word ptr [rax]
        mov     edx, \pi
        mov     esi, \pj
        shr     edx, 16
        shr     esi, 16
        cmp     esi, edx
        cmovb   edx, esi
        add     eax, edx
        cmp     eax, r11d
        cmova   r11d, eax
        .endm
heur_m2:
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        mov     rsi, [r15 + H_CP]
        mov     rax, rdi
        and     rax, r9
        movzx   r11d, word ptr [rsi + C_DIST + rax*2]
        mov     r10d, [rsi + C_POS + rax*4]     # pos | off << 16
        shrx    rdi, rdi, r8
        and     rdi, r9
        mov     rsi, [r15 + H_CP + 8]
        movzx   edx, word ptr [rsi + C_DIST + rdi*2]
        cmp     edx, r11d
        cmova   r11d, edx
        mov     ecx, [rsi + C_POS + rdi*4]
        MPAIR   r10d, r10w, ecx, cx, 0
        mov     eax, r11d
        ret
heur_m3:
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
        mov     rsi, [r15 + H_CP]
        mov     rax, rdi
        and     rax, r9
        movzx   r11d, word ptr [rsi + C_DIST + rax*2]
        mov     r10d, [rsi + C_POS + rax*4]
        shrx    rdi, rdi, r8
        mov     rax, rdi
        and     rax, r9
        mov     rsi, [r15 + H_CP + 8]
        movzx   edx, word ptr [rsi + C_DIST + rax*2]
        cmp     edx, r11d
        cmova   r11d, edx
        mov     ecx, [rsi + C_POS + rax*4]
        shrx    rdi, rdi, r8
        and     rdi, r9
        mov     rsi, [r15 + H_CP + 16]
        movzx   edx, word ptr [rsi + C_DIST + rdi*2]
        cmp     edx, r11d
        cmova   r11d, edx
        mov     r9d, [rsi + C_POS + rdi*4]
        MPAIR   r10d, r10w, ecx, cx, 0
        MPAIR   r10d, r10w, r9d, r9w, 1
        MPAIR   ecx, cx, r9d, r9w, 2
        mov     eax, r11d
        ret

# ---------------------------------------------------------------- astar
# astar() -> eax error, rdx answer.  Clobbers rbx, r12-r14 and the scratch registers.
# Hash slot: state (8), gen<<16 | best g (4).  Node: state (8), next (2), g (2), slot (4);
# the slot saves the probe when the node is popped (a stale node has g above the slot's).
        .set    N_ST,   0
        .set    N_NEXT, 8
        .set    N_G,    10
        .set    N_SLOT, 12
        .set    S_KEY,  0
        .set    S_VAL,  8
astar:
        mov     eax, [r15 + H_GEN]
        inc     eax
        and     eax, 0x7FFF
        jnz     1f
        inc     eax                             # never 0 (fresh memory)
1:      mov     [r15 + H_GEN], eax
        mov     [rbp + L_T2], eax               # gen
        lea     rdi, [r15 + H_HEAD]
        mov     ecx, MAXF / 2
        mov     rax, -1
        rep stosq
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
        call    [r15 + H_HFN]
        cmp     eax, INF16
        jae     .Las_err7
        mov     r14d, eax                       # f
        # insert start, g = 0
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
        # push start into bucket f
        lea     rdi, [r15 + H_ARENA]
        mov     [rdi + N_ST], r12
        mov     word ptr [rdi + N_G], 0
        mov     [rdi + N_SLOT], eax
        mov     eax, [r15 + H_HEAD + r14*4]
        mov     [rdi + N_NEXT], ax
        mov     dword ptr [r15 + H_HEAD + r14*4], 0
        mov     dword ptr [rbp + L_T1], 1

.Las_pop:
        cmp     r14d, MAXF
        jae     .Las_err7
        mov     eax, [r15 + H_HEAD + r14*4]
        cmp     eax, EMPTY
        jne     1f
        inc     r14d
        jmp     .Las_pop
1:      shl     rax, 4
        lea     rsi, [r15 + H_ARENA + rax]      # node
        movzx   ecx, word ptr [rsi + N_NEXT]
        mov     edx, EMPTY
        cmp     ecx, 0xFFFF
        cmove   ecx, edx
        mov     [r15 + H_HEAD + r14*4], ecx
        shl     rcx, 4
        prefetcht0 [r15 + H_ARENA + rcx]        # the next node of this bucket
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xA0]  # pops
#endif
        mov     r12, [rsi + N_ST]               # s
        movzx   ebx, word ptr [rsi + N_G]       # g
        mov     eax, [rsi + N_SLOT]
        shl     rax, 4
        movzx   r11d, word ptr [r15 + H_HTAB + rax + S_VAL]     # best g of s (checked below)
        # successors: lane d of ymm0 = state after letter d
        vpxor   ymm0, ymm0, ymm0
        xor     ecx, ecx
        xor     edx, edx                        # shift
        mov     r8d, [r15 + H_BITS]
        mov     r9, [r15 + H_BMASK]
5:      mov     rsi, [r15 + H_CP + rcx*8]
        shrx    rax, r12, rdx
        and     rax, r9
        vpmovzxwq ymm1, qword ptr [rsi + C_TRANS + rax*8]
        vmovd   xmm2, edx
        vpsllq  ymm1, ymm1, xmm2
        vpor    ymm0, ymm0, ymm1
        add     edx, r8d
        inc     ecx
        cmp     ecx, [r15 + H_NCH]
        jb      5b
        vmovdqu [rbp + L_SUCC], ymm0
        # hash the four successors now (one AVX-512DQ vpmullq) and prefetch their slots
        mov     rcx, HASHMUL
        vpbroadcastq ymm1, rcx
        vpmullq ymm1, ymm0, ymm1
        vpsrlq  ymm1, ymm1, 64 - HBITS
        vpmovqd [rbp + L_SLOT], ymm1
        .irp    d, 0, 1, 2, 3
        mov     eax, [rbp + L_SLOT + \d*4]
        shl     eax, 4
        prefetcht0 [r15 + H_HTAB + rax]
        .endr
        cmp     r11d, ebx
        jb      .Las_pop                        # stale: a better g was found later
        cmp     r12, [rbp + L_GOAL]
        je      .Las_goal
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
        jne     7f
        cmp     [r15 + H_HTAB + rsi + S_KEY], r12
        je      7f                              # ours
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
        call    [r15 + H_HFN]
        cmp     eax, INF16
        jae     .Las_next                       # dead end
        add     eax, ebx                        # f2
        cmp     eax, MAXF
        jae     .Las_err6
        mov     edx, [rbp + L_T1]               # narena
        cmp     edx, MAXNODES
        jae     .Las_err6
        mov     rsi, rdx
        shl     rsi, 4
        lea     rsi, [r15 + H_ARENA + rsi]
        mov     [rsi + N_ST], r12
        mov     word ptr [rsi + N_G], bx
        mov     ecx, [rbp + L_T3]
        mov     [rsi + N_SLOT], ecx
        mov     ecx, [r15 + H_HEAD + rax*4]
        mov     [rsi + N_NEXT], cx              # EMPTY truncates to 0xFFFF
        mov     [r15 + H_HEAD + rax*4], edx
        inc     edx
        mov     [rbp + L_T1], edx
#ifdef PROFILE
        inc     qword ptr [r15 + H_DBG + 0xB8]  # pushes
#endif
        cmp     eax, r14d
        cmovb   r14d, eax
.Las_next:
        inc     r13d
        cmp     r13d, 4
        jb      .Las_succ
        jmp     .Las_pop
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
