# day09.S -- AoC 2026 day 9 "Peaceful Parlor", x86-64 AVX2 + AVX-512 (F/BW/VL/VBMI/VNNI)
# + BMI1/BMI2/POPCNT, no libc.  Tuned for the AMD Ryzen 7 255 (Zen 4).
#
# Exports the aoc.h contract: day09_load / day09_solve / day09_free.
#
# The input is a W x H grid (W, H <= 254) of mainboard traces: the six pipe pieces
# | - F 7 L J, '#' for a hole and '.' for a trace whose shape is unknown.  Printing a
# piece at (row, col) takes time[piece] * (1 + row + 1000 col) microseconds, with
# time = {|:2, -:3, F:5, 7:7, L:11, J:13}.
# Part 1: the print time of the pieces that follow from their neighbours alone.
# Part 2: the print time of the whole board once every trace is part of one closed
#         loop through every non-'#' cell.
#
# Everything is about edges, not pieces.  Each cell has four edges (up, right, down,
# left) and a piece is the pair of edges it connects; a cell on the loop has exactly
# two live edges.  A cell is one byte: bits 0-3 the edges known to be ON, bits 4-7 the
# edges known to be OFF, so an edge is decided when either bit is set and both set is a
# contradiction.  An edge is stored twice, once in each of its cells, and every decision
# is written to both.  '#' cells and the one-cell border around the grid are 0xf0 (all
# four edges off); a parsed piece is only its two OFF bits, so that its two ON edges are
# decided by the same degree rule as everything else and go through the same bookkeeping.
#
# Two rules.  The degree rule: two ON bits known, the rest go OFF; two OFF bits known,
# the rest go ON; an overlap, three ON or three OFF is a contradiction.  The single-loop
# rule: every chain of live edges keeps, at each of its two end cells, the index of the
# other end (other[]), updated in O(1) when an edge joins two chains; an undecided edge
# between the two ends of one chain would close a loop early, so it goes OFF, except when
# it would be the last edge of all.
#
# Part 1 is the degree rule alone, and it runs as vector sweeps: a 32-cell chunk gathers
# the bits its neighbours have decided (the cell below's up edge is its own down edge,
# so take that cell's bits 0 and 4 shifted up two, and so on for the other three sides;
# holes and the border are 0xf0 and need no special case; vpternlogd bit-selects let
# two neighbours share one shift), then applies the rule as two vpermb lookups (ON
# nibble -> OFF bits to add, OFF nibble -> ON bits to add; 0xff for a contradiction,
# which then persists as overlapping bits).  Rows are swept red-black (odd rows, then
# even) a chunk column at a time, so that no load reads a store from the previous few
# iterations.  Most of the board settles in the first two sweeps; when a sweep changes
# fewer than 600 cells, one last pass over every chunk (which also catches any
# contradiction) queues the few remaining deductions on a FIFO worklist, where deciding
# an edge queues the other cell if the rule then has something to say about it.  Score
# (part 1).
#
# Part 2 needs the chains: a walk from every cell with one live edge to the other end
# fills other[], six chains at a time so that their dependent loads overlap.  A step is
# next = steps[cur] - prev, with steps[c] = 2 c + (the summed index steps of c's live
# edges) mod 2^16 built by the scan that finds the ends.  The live edges it visits must
# account for every ON bit on the board (a cycle closed early is a contradiction, a
# cycle of all N cells is the answer).  The walk also keeps the chains whose two ends
# are adjacent.  Then the single-loop rule joins in: check those ends, drain the
# worklist (now also maintaining other[] and live).  Both examples and the puzzle input
# close here with nothing left to guess.  If anything were still undecided, the first
# unknown edge in row-major order is guessed ON with a snapshot of the cells and other[]
# arrays; a contradiction restores the snapshot and takes the edge OFF (depth <= 32).
# Score (part 2).
# Scoring is one pass: a vpermb turns the ON nibble into the piece's time, and two
# vpdpbusd accumulate t (1 + row) and t col, combined as A + 1000 C.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]        n         qword, bytes of text
#   [8]        maplen    qword
#   [16]       W, H      dwords
#   [24]       rows      dword, H + 2 (grid rows including the border)
#   [28]       ncells    dword, non-'#' cells: the number of edges of the loop
#   [32]       phase     dword, 0 while the single-loop rule is off
#   [36]       depth     dword, snapshots taken
#   [48]       delta     8 dwords, the cell index step up, right, down, left, twice
#                        (indexed by an ON or an OFF bit)
#   [0x400]    dtab      the degree table (.Ltable), 256 bytes
#   [0x1000]   cells     256 x 256 bytes, cell (r, c) of the input at (r+1)*256 + c+1
#   [0x11000]  other     65536 x u16, the other end of the chain ending here
#   [0x31000]  work      u16 FIFO queue of cells to look at
#   [0x131000] meta      per snapshot: dword live, u16 cell, byte bit of the guess
#   [0x132000] pairs     up to 1024 x (dword, dword): chains whose two ends are adjacent
#   [0x134000] ends      u16 list of the cells with one live edge after part 1
#   [0x154000] steps     65536 x u16, steps[c] = 2 c + sum[ON nibble of c] (mod 2^16)
#   [0x175000] snap      32 x (cells, other) snapshots
#   [0x775000] text      n bytes of input, followed by >= 64 zero bytes
#
# Error codes from solve: 1 a bad character or shape (W or H 0 or over 254, ragged
#   lines), 2 no single loop fits (a contradiction with nothing left to backtrack),
#   3 more than 32 nested guesses.

        .set    H_N,        0
        .set    H_MAPLEN,   8
        .set    H_W,        16
        .set    H_H,        20
        .set    H_ROWS,     24
        .set    H_NCELLS,   28
        .set    H_PHASE,    32
        .set    H_DEPTH,    36
        .set    H_DELTA,    48
        .set    DTAB,       0x400
        .set    CELLS,      0x1000
        .set    OTHER,      0x11000
        .set    WORK,       0x31000
        .set    META,       0x131000
        .set    PAIRS,      0x132000
        .set    MAXPAIRS,   1024
        .set    ENDS,       0x134000
        .set    STEPS,      0x154000
        .set    SNAP,       0x175000
        .set    SNAP_SIZE,  0x30000             # cells (64K) + other (128K)
        .set    MAXDEPTH,   32
        .set    PARK_A,     0                   # two border corner cells, never walked
        .set    PARK_B,     1
        .set    NSLOTS,     6                   # chains walked at once
        .set    THRESH,     600                 # cells changed per sweep below which the
                                                #   worklist takes over
        .set    TEXT,       SNAP + MAXDEPTH * SNAP_SIZE

        .intel_syntax noprefix

# The chain walk keeps five slots in flight; a slot is (cell, previous cell) in two
# registers.  A step computes the next cell into the previous cell's register, so the
# two registers swap roles every step and the walk loop is unrolled twice: STEP and
# ENDED take (cur, prev) in the order of that half.

# REFILL k, cur32, cur16, cur64, prev32, prev64, next: slot k takes the next end of the
# list whose chain has not been walked yet (other[] of that end still 0) and continues
# at next.  Both registers get the cell, so either role order works for the next step.
# With the list exhausted the slot is parked on the two-cell cycle PARK_A <-> PARK_B
# (other[0], see .Lsum_tab), set up for the swapped role order of the next half; the
# walk ends when all five slots are parked.
        .macro  REFILL k, cur32, cur16, cur64, prev32, prev64, next
.Lrf\@:
        mov     rax, [rsp + 40]
        cmp     rax, [rsp + 32]
        jae     .Lpk\@
        movzx   \cur32, word ptr [rax]
        add     qword ptr [rsp + 40], 2
        cmp     word ptr [r15 + OTHER + \cur64*2], 0
        jne     .Lrf\@                          # already the far end of a walked chain
        mov     [rsp + 112 + 2*\k], \cur16
        mov     [rsp + 128 + 4*\k], r14d         # the half it starts in
        mov     \prev32, \cur32                 # came from nowhere: the step is the one edge
        jmp     \next
.Lpk\@:
        mov     \prev32, PARK_A
        mov     \cur32, PARK_B
        inc     dword ptr [rsp + 80]
        cmp     dword ptr [rsp + 80], NSLOTS
        jb      \next
        jmp     .Lwalk_done
        .endm

# STEP k, h, cur32, cur64, prev32, prev64: slot k moves one cell along its chain, the
# next cell into prev; at the far end (next = cur) it records the pair and refills.
        .macro  STEP k, h, cur32, cur64, prev16, prev32
        neg     \prev16
        add     \prev16, [r15 + STEPS + \cur64*2]   # the next cell; cur itself at an end
        cmp     \prev32, \cur32
        je      .Lend_\k\h
.Lskip_\k\h:
        .endm

# ENDED k, h, cur32, cur16, cur64, prev32, prev64: the chain of slot k ended at cur
# (prev = cur too).  Steps taken: the halves since it started, less the final one.
        .macro  ENDED k, h, cur32, cur16, cur64, prev32, prev64
.Lend_\k\h:
        movzx   eax, word ptr [rsp + 112 + 2*\k]  # where it started
        mov     [r15 + OTHER + rax*2], \cur16
        mov     [r15 + OTHER + \cur64*2], ax
        cmp     eax, \cur32
        jae     1f                              # the walk from the other end counts
        mov     eax, r14d
        sub     eax, [rsp + 128 + 4*\k]
        lea     eax, [rax - 1]
        add     [rsp + 84], eax
        movzx   \prev32, word ptr [rsp + 112 + 2*\k]   # prev is free: the start again
        lea     eax, [\prev64 + 256]
        sub     eax, \cur32                     # 255 or 0: the ends are adjacent
        cmp     eax, 255
        ja      1f
        je      2f
        test    eax, eax
        jnz     1f
2:
        mov     eax, [rsp + 96]                 # keep the pair for the single-loop rule
        cmp     eax, MAXPAIRS
        jae     3f
        mov     [r15 + PAIRS + rax*8], \prev32
        mov     [r15 + PAIRS + rax*8 + 4], \cur32
        inc     dword ptr [rsp + 96]
        jmp     1f
3:
        mov     dword ptr [rsp + 100], 1        # too many: scan every chain instead
1:
        REFILL  \k, \cur32, \cur16, \cur64, \prev32, \prev64, .Lskip_\k\h
        .endm

        .text

        .globl  day09_load
        .type   day09_load, @function
# void *day09_load(const char *path)
day09_load:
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

        lea     r14, [r12 + TEXT + 64 + 4095]   # tables + text + slack, page rounded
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
        test    r13, r13                        # make sure the text ends in '\n'
        jz      .Lnl_add
        cmp     byte ptr [r15 + TEXT + r13 - 1], 10
        je      .Lnl_ok
.Lnl_add:
        mov     byte ptr [r15 + TEXT + r13], 10
        inc     r13
.Lnl_ok:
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
        .size   day09_load, .-day09_load


        .globl  day09_solve
        .type   day09_solve, @function
# int day09_solve(void *h, int64_t *part1, int64_t *part2)
#
# Register roles for the whole solve and its helpers:
#   r15 h   r12 cells   r13 other   r14 work queue tail (next free slot)
#   rbx work queue head (next to pop)   ebp live edges
#   (the chain walk borrows all of them but r15; see there)
day09_solve:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 160
        # [rsp] part1*  [rsp+8] part2*  [rsp+16] saved rbx  [rsp+24] live during the walk
        # [rsp+32] end of the ends list  [rsp+40] its read pointer
        # [rsp+48] 5 x u16 start cell of each walking slot  [rsp+58] 5 x dword its steps
        # [rsp+80] active slots  [rsp+84] edges walked
        mov     [rsp], rsi                      # part1*
        mov     [rsp + 8], rdx                  # part2*
        mov     r15, rdi
        vbroadcasti128 ymm0, [rip + .Ldelta]     # twice: indexed by an ON or OFF bit
        vmovdqu [r15 + H_DELTA], ymm0
        lea     r12, [r15 + CELLS]
        lea     r13, [r15 + OTHER]
        lea     r14, [r15 + WORK]
        lea     rbx, [r15 + WORK]               # queue head
        lea     rsi, [rip + .Ltable]
        xor     ecx, ecx
.Ltcopy:
        vmovdqu ymm0, [rsi + rcx]
        vmovdqu [r15 + DTAB + rcx], ymm0
        add     ecx, 32
        cmp     ecx, 256
        jb      .Ltcopy
        xor     ebp, ebp
        mov     dword ptr [r15 + H_PHASE], 0
        mov     dword ptr [r15 + H_DEPTH], 0

        # ---- shape: W is the first line, H = n / (W + 1) ----
        lea     rsi, [r15 + TEXT]
        mov     rcx, [r15 + H_N]
        xor     eax, eax
.Lfind_nl:
        cmp     rax, rcx
        jae     .Lerr_shape
        cmp     byte ptr [rsi + rax], 10
        je      .Lgot_w
        inc     eax
        jmp     .Lfind_nl
.Lgot_w:
        test    eax, eax
        jz      .Lerr_shape
        cmp     eax, 254
        ja      .Lerr_shape
        mov     [r15 + H_W], eax
        lea     edi, [rax + 1]
        mov     rax, rcx
        xor     edx, edx
        div     rdi                             # rax = H, rdx = leftover bytes
        test    rdx, rdx
        jnz     .Lerr_shape
        test    eax, eax
        jz      .Lerr_shape
        cmp     eax, 254
        ja      .Lerr_shape
        mov     [r15 + H_H], eax
        lea     ecx, [rax + 2]
        mov     [r15 + H_ROWS], ecx

        # ---- every cell of rows 0..H+1 starts as a hole: all four edges off ----
        vpbroadcastb ymm0, byte ptr [rip + .Lcf0]
        mov     rdi, r12
        lea     ecx, [rcx*8]                    # rows * 256 / 32
.Lfill:
        vmovdqa [rdi], ymm0
        add     rdi, 32
        dec     ecx
        jnz     .Lfill

        # ---- parse: 32 characters -> 32 cell bytes ----
        # (c ^ c >> 4) & 15 separates the eight characters: . # | - F 7 L J map to
        # c 1 b f 2 4 8 e.  One table gives the cell byte (a piece's two OFF bits), the
        # other the character that index must have come from.
        vbroadcasti128 ymm15, [rip + .Linit_tab]
        vbroadcasti128 ymm14, [rip + .Lchar_tab]
        vpbroadcastb ymm13, byte ptr [rip + .Lc0f]
        vpbroadcastb ymm12, byte ptr [rip + .Lchash]
        vpbroadcastb ymm5, byte ptr [rip + .Lcf0]
        lea     rsi, [r15 + TEXT]               # this row's text
        lea     rdi, [r12 + 256 + 1]            # this row's cells, column 1
        mov     r8d, [r15 + H_H]
        mov     r9d, [r15 + H_W]
        xor     r10d, r10d                      # '#' cells
.Lprow:
        cmp     byte ptr [rsi + r9], 10         # every line is W characters long
        jne     .Lerr_shape
        xor     ecx, ecx
.Lpchunk:
        vmovdqu ymm0, [rsi + rcx]
        vpsrlw  ymm1, ymm0, 4
        vpxor   ymm1, ymm1, ymm0
        vpand   ymm1, ymm1, ymm13
        vpshufb ymm2, ymm15, ymm1               # cell bytes
        vpshufb ymm3, ymm14, ymm1               # the character each index stands for
        vpcmpeqb ymm3, ymm3, ymm0
        vpmovmskb eax, ymm3                     # valid characters
        vpcmpeqb ymm4, ymm0, ymm12
        vpmovmskb edx, ymm4                     # '#'
        vmovdqu [rdi + rcx], ymm2
        mov     r11d, r9d
        sub     r11d, ecx                       # characters left in the row
        cmp     r11d, 32
        jae     .Lpfull
        bzhi    eax, eax, r11d
        bzhi    edx, edx, r11d
        mov     ecx, -1
        bzhi    ecx, ecx, r11d
        cmp     eax, ecx
        jne     .Lerr_shape
        popcnt  edx, edx
        add     r10d, edx
        jmp     .Lprow_end
.Lpfull:
        cmp     eax, -1
        jne     .Lerr_shape
        popcnt  edx, edx
        add     r10d, edx
        add     ecx, 32
        cmp     ecx, r9d
        jb      .Lpchunk
.Lprow_end:
        vmovdqu [rdi + r9], ymm5                # the last chunk overran the right border:
        lea     rsi, [rsi + r9 + 1]             #   border and padding back to holes
        add     rdi, 256
        dec     r8d
        jnz     .Lprow
        mov     eax, [r15 + H_W]
        imul    eax, [r15 + H_H]
        sub     eax, r10d
        mov     [r15 + H_NCELLS], eax

        # ---- part 1: sweeps of the degree rule ----
        lea     r11d, [r9 + 31]
        shr     r11d, 5                         # chunk columns
        # The sweeps use AVX-512 (VL/BW/VBMI) at ymm width: the gather is two
        # vpternlogd bit-selects that merge two neighbours each before one shift, and
        # the degree rule is two vpermb lookups (the ON nibble -> OFF bits to add, the
        # OFF nibble -> ON bits to add) and one three-way OR.  Contradictions are not
        # looked for here: they persist, and the final pass below finds them.
        #   ymm16 0x11  ymm17 0x44  ymm18 0xcc  ymm19 ON -> OFF bits  ymm20 OFF -> ON bits
        vpbroadcastb ymm16, byte ptr [rip + .Lc11]
        vpbroadcastb ymm17, byte ptr [rip + .Lc44]
        vpbroadcastb ymm18, byte ptr [rip + .Lccc]
        vmovdqu64 ymm19, [rip + .Lon_tab]
        vmovdqu64 ymm20, [rip + .Loff_tab]
        mov     r9d, [r15 + H_H]
.Lsweep:
        xor     r10d, r10d                      # cells changed this sweep
        xor     ecx, ecx                        # chunk column
.Lsw_col:
        mov     edi, ecx
        shl     edi, 5
        lea     rdi, [r12 + rdi + 1]
        mov     r8d, 1                          # row parity: odd rows first, then even
.Lsw_parity:
        mov     esi, r8d
        shl     esi, 8
        add     rsi, rdi
        mov     edx, r8d
.Lsw_row:
        vmovdqu ymm0, [rsi]
        vmovdqu ymm1, [rsi + 256]               # below's bits 0,4 | left's bits 1,5 ...
        vpternlogd ymm1, ymm16, [rsi - 1], 0xe2
        vpsllw  ymm1, ymm1, 2                   # ... -> our down 2,6 and left 3,7
        vmovdqu ymm3, [rsi - 256]               # above's bits 2,6 | right's bits 3,7 ...
        vpternlogd ymm3, ymm17, [rsi + 1], 0xe2
        vpsrlw  ymm3, ymm3, 2                   # ... -> our up 0,4 and right 1,5
        vpternlogd ymm1, ymm18, ymm3, 0xe2      # 0xcc from the first, 0x33 the second
        vpor    ymm1, ymm1, ymm0
        vpermb  ymm2, ymm1, ymm19               # two ON: the rest OFF
        vpsrlw  ymm3, ymm1, 4
        vpermb  ymm3, ymm3, ymm20               # two OFF: the rest ON
        vpternlogd ymm2, ymm3, ymm1, 0xfe
        vmovdqu [rsi], ymm2
        vpcmpneqb k1, ymm2, ymm0
        kmovd   eax, k1
        popcnt  eax, eax
        add     r10d, eax
        add     rsi, 512
        add     edx, 2
        cmp     edx, r9d
        jbe     .Lsw_row
        dec     r8d
        jz      .Lsw_parity
        inc     ecx
        cmp     ecx, r11d
        jb      .Lsw_col
        cmp     r10d, THRESH
        jae     .Lsweep
        mov     r9d, [r15 + H_W]

        # ---- the last few deductions on a worklist ----
        # One more pass over every chunk gathers what the last sweep decided (the rule is
        # not applied), pushes every cell it would act on, and catches any contradiction.
        vpbroadcastb ymm21, byte ptr [rip + .Lc0f]
        kxord   k7, k7, k7                      # contradictions
        xor     ecx, ecx
.Lseed_col:
        mov     edi, ecx
        shl     edi, 5
        lea     rdi, [r12 + rdi + 1]
        mov     r8d, 1
.Lseed_parity:
        mov     esi, r8d
        shl     esi, 8
        add     rsi, rdi
        mov     edx, r8d
.Lseed_row:
        vmovdqu ymm0, [rsi]                     # the sweep's gather and rule
        vmovdqu ymm1, [rsi + 256]
        vpternlogd ymm1, ymm16, [rsi - 1], 0xe2
        vpsllw  ymm1, ymm1, 2
        vmovdqu ymm3, [rsi - 256]
        vpternlogd ymm3, ymm17, [rsi + 1], 0xe2
        vpsrlw  ymm3, ymm3, 2
        vpternlogd ymm1, ymm18, ymm3, 0xe2
        vpor    ymm1, ymm1, ymm0
        vpermb  ymm2, ymm1, ymm19
        vpsrlw  ymm3, ymm1, 4
        vpermb  ymm3, ymm3, ymm20
        vpternlogd ymm2, ymm3, ymm1, 0xfe       # the cell as the rule would leave it
        vmovdqu [rsi], ymm1                     # store the gather only
        vpsrlw  ymm3, ymm2, 4
        vpternlogd ymm3, ymm2, ymm21, 0x80      # ON & OFF & 0x0f: a contradiction
        vptestmb k2, ymm3, ymm3
        kord    k7, k7, k2
        vpcmpneqb k1, ymm2, ymm1                # the cells the rule acts on
        kmovd   eax, k1
        test    eax, eax
        jz      .Lseed_next
        mov     r9, rsi
        sub     r9, r12                         # index of the chunk's first cell
.Lseed_bit:
        tzcnt   r10d, eax
        add     r10d, r9d
        mov     [r14], r10w
        add     r14, 2
        blsr    eax, eax
        jnz     .Lseed_bit
.Lseed_next:
        add     rsi, 512
        add     edx, 2
        cmp     edx, [r15 + H_H]
        jbe     .Lseed_row
        dec     r8d
        jz      .Lseed_parity
        inc     ecx
        cmp     ecx, r11d
        jb      .Lseed_col
        kortestd k7, k7
        jnz     .Lerr_nosol_v
        vzeroupper
        call    .Ldrain
        test    eax, eax
        jnz     .Lerr_nosol
        call    .Lscore
        mov     rdi, [rsp]
        mov     [rdi], rax

        # ---- the chains: other[] for every end, and live ----
        # live = half the ON bits on the board
        vbroadcasti128 ymm15, [rip + .Lpop_tab]
        vpbroadcastb ymm14, byte ptr [rip + .Lc0f]
        vpbroadcastb ymm13, byte ptr [rip + .Lc01]
        vpxor   ymm0, ymm0, ymm0
        vpxor   ymm1, ymm1, ymm1
        lea     rdi, [r15 + ENDS]               # the cells with one live edge, in order
        lea     rsi, [r12 + 256 + 1]
        # steps[cell] = 2 cell + sum[ON nibble] (mod 2^16): a walk at cur, from prev,
        # goes on to steps[cur] - prev
        vmovdqu64 zmm16, [rip + .Lsum_tab]
        vmovdqu64 zmm19, [rip + .Lramp]         # 2 x the index of each cell of the chunk
        mov     eax, 2*(256 + 1)
        vpbroadcastw zmm18, eax
        vpaddw  zmm19, zmm19, zmm18
        mov     eax, 64
        vpbroadcastw zmm18, eax                 # 2 x 32 cells
        mov     eax, 512
        vpbroadcastw zmm20, eax                 # 2 x one row
        lea     r10, [r15 + STEPS + 2*(256 + 1)]
        mov     r8d, [r15 + H_H]
.Lxrow:
        xor     ecx, ecx
        vmovdqa64 zmm17, zmm19
        vpaddw  zmm19, zmm19, zmm20
.Lxchunk:
        vpmovzxbw zmm4, [rsi + rcx]
        vpermw  zmm4, zmm4, zmm16
        vpaddw  zmm4, zmm4, zmm17
        vpaddw  zmm17, zmm17, zmm18
        vmovdqu64 [r10 + rcx*2], zmm4
        vmovdqu ymm2, [rsi + rcx]
        vpand   ymm2, ymm2, ymm14
        vpshufb ymm2, ymm15, ymm2               # live edges per cell
        vpsadbw ymm3, ymm2, ymm1
        vpaddq  ymm0, ymm0, ymm3
        vpcmpeqb ymm2, ymm2, ymm13              # exactly one: the end of a chain
        vpmovmskb eax, ymm2
        test    eax, eax
        jz      .Lxchunk_next
        lea     r9, [rsi + rcx]
        sub     r9, r12                         # index of the chunk's first cell
.Lxbit:
        tzcnt   edx, eax
        add     edx, r9d
        mov     [rdi], dx
        mov     word ptr [r15 + OTHER + rdx*2], 0       # not walked yet
        add     rdi, 2
        blsr    eax, eax
        jnz     .Lxbit
.Lxchunk_next:
        add     ecx, 32
        cmp     ecx, [r15 + H_W]
        jb      .Lxchunk
        add     rsi, 256
        add     r10, 512
        dec     r8d
        jnz     .Lxrow
        mov     [rsp + 32], rdi                 # end of the list
        vextracti128 xmm1, ymm0, 1
        vpaddq  xmm0, xmm0, xmm1
        vpshufd xmm1, xmm0, 0xee
        vpaddq  xmm0, xmm0, xmm1
        vmovd   ebp, xmm0
        shr     ebp, 1                          # live
        vzeroupper

        # Walk every chain from one end to the other, six chains at a time so that the
        # dependent loads of one overlap with the others'.  A step from cell c, having
        # come from cell p, goes to 2c + sum[c's ON nibble] - p = steps[c] - p: the step
        # of the edge we did not arrive by, and c itself at an end (one edge, the one we
        # arrived by).  A slot takes the next end of the list whose other[] is still 0
        # (the scan above zeroed it; a walk that arrives at an end sets it), walks to
        # the far end, records the pair in other[] and takes the next.  Two slots may
        # walk the same chain from both ends when both were taken before either arrived;
        # the walk that started at the smaller index is the one whose steps count, so
        # the edges on chains are counted exactly once.  r14 counts half-steps.
        #   (r8, r9) (r10, r11) (rcx, rdx) (rsi, rdi) (rbx, rbp) (r12, r13): the two
        #   registers of slots 0-5 (cell and previous cell, roles swapping each half);
        #   eax scratch
        mov     [rsp + 16], rbx
        mov     [rsp + 24], rbp
        mov     [rsp + 88], r14
        lea     rax, [r15 + ENDS]
        mov     [rsp + 40], rax
        mov     qword ptr [rsp + 80], 0         # parked slots, edges walked
        mov     qword ptr [rsp + 96], 0         # adjacent pairs, overflow
        mov     dword ptr [r15 + STEPS + 2*PARK_A], 2   # the park cycle: 2 - 1 = 1, 0 - 0 = 0
        xor     r14d, r14d                      # halves stepped
        REFILL  0, r9d, r9w, r9, r8d, r8, .Lwfill1
.Lwfill1:
        REFILL  1, r11d, r11w, r11, r10d, r10, .Lwfill2
.Lwfill2:
        REFILL  2, edx, dx, rdx, ecx, rcx, .Lwfill3
.Lwfill3:
        REFILL  3, edi, di, rdi, esi, rsi, .Lwfill4
.Lwfill4:
        REFILL  4, ebp, bp, rbp, ebx, rbx, .Lwfill5
.Lwfill5:
        REFILL  5, r13d, r13w, r13, r12d, r12, .Lwalk
        .p2align 4
.Lwalk:
        inc     r14d
        STEP    0, a, r8d, r8, r9w, r9d
        STEP    1, a, r10d, r10, r11w, r11d
        STEP    2, a, ecx, rcx, dx, edx
        STEP    3, a, esi, rsi, di, edi
        STEP    4, a, ebx, rbx, bp, ebp
        STEP    5, a, r12d, r12, r13w, r13d
        inc     r14d
        STEP    0, b, r9d, r9, r8w, r8d
        STEP    1, b, r11d, r11, r10w, r10d
        STEP    2, b, edx, rdx, cx, ecx
        STEP    3, b, edi, rdi, si, esi
        STEP    4, b, ebp, rbp, bx, ebx
        STEP    5, b, r13d, r13, r12w, r12d
        jmp     .Lwalk
.Lwalk_done:
        mov     ebp, [rsp + 24]                 # live
        mov     rbx, [rsp + 16]
        mov     r14, [rsp + 88]
        lea     r12, [r15 + CELLS]
        lea     r13, [r15 + OTHER]
        cmp     ebp, [rsp + 84]                 # every live edge is on a chain?
        je      .Lp2_start
        # some live edges are not on any chain: a closed loop exists already.  It is the
        # answer if it runs through every cell, otherwise there is no solution.
        cmp     ebp, [r15 + H_NCELLS]
        jne     .Lerr_nosol
        mov     esi, 257                        # walk from the first cell that is not a hole
.Lwfind:
        movzx   eax, byte ptr [r12 + rsi]
        and     eax, 15
        jnz     .Lwfound
        inc     esi
        jmp     .Lwfind
.Lwfound:
        tzcnt   edx, eax
        mov     ecx, esi
        xor     r10d, r10d
.Lwcycle:
        add     ecx, [r15 + H_DELTA + rdx*4]
        inc     r10d
        movzx   eax, byte ptr [r12 + rcx]
        and     eax, 15
        xor     edx, 2
        btr     eax, edx
        tzcnt   edx, eax
        cmp     ecx, esi
        jne     .Lwcycle
        cmp     r10d, ebp                       # the one cycle has all the edges
        jne     .Lerr_nosol
        jmp     .Lp2_done

        # ---- part 2: the single-loop rule joins in ----
.Lp2_start:
        mov     dword ptr [r15 + H_PHASE], 1
        lea     eax, [rbp + 1]
        cmp     eax, [r15 + H_NCELLS]
        jae     .Lp2_drain                      # solved, or one edge short of it
        # the chains formed so far: are the two ends of any of them adjacent?  The
        # walk kept the chains whose ends are (unless there were too many)
        cmp     dword ptr [rsp + 100], 0
        jne     .Lescan_all
        xor     esi, esi
.Lpairs:
        cmp     esi, [rsp + 96]
        jae     .Lp2_drain
        mov     r10d, [r15 + PAIRS + rsi*8]
        mov     r8d, [r15 + PAIRS + rsi*8 + 4]
        inc     esi
        call    .Lcheck_ends
        jmp     .Lpairs
.Lescan_all:
        lea     rsi, [r15 + ENDS]
.Lescan:
        cmp     rsi, [rsp + 32]
        jae     .Lp2_drain
        movzx   r10d, word ptr [rsi]
        add     rsi, 2
        movzx   r8d, word ptr [r13 + r10*2]     # its other end
        cmp     r8d, r10d
        jbe     .Lescan                         # each chain once
        call    .Lcheck_ends
        jmp     .Lescan
.Lp2_drain:
        call    .Ldrain
        test    eax, eax
        jnz     .Lbacktrack
        cmp     ebp, [r15 + H_NCELLS]
        je      .Lp2_done

        # ---- nothing follows: guess the first unknown edge ON, with a snapshot ----
        mov     r8d, 1
.Lgrow:
        mov     esi, r8d
        shl     esi, 8
        inc     esi
        mov     ecx, [r15 + H_W]
.Lgcell:
        movzx   eax, byte ptr [r12 + rsi]
        mov     edi, eax
        shr     edi, 4
        or      eax, edi
        not     eax
        and     eax, 15                         # the undecided edges
        jnz     .Lguess
        inc     esi
        dec     ecx
        jnz     .Lgcell
        inc     r8d
        cmp     r8d, [r15 + H_H]
        jbe     .Lgrow
        jmp     .Lerr_nosol                     # everything decided, yet no loop
.Lguess:
        tzcnt   edx, eax                        # the edge
        mov     eax, [r15 + H_DEPTH]
        cmp     eax, MAXDEPTH
        jae     .Lerr_depth
        lea     r9, [r15 + META]
        mov     [r9 + rax*8], ebp
        mov     [r9 + rax*8 + 4], si
        mov     [r9 + rax*8 + 6], dl
        inc     dword ptr [r15 + H_DEPTH]
        imul    rax, rax, SNAP_SIZE
        lea     rdi, [r15 + SNAP + rax]
        push    rsi
        push    rdx
        mov     rsi, r12
        mov     ecx, [r15 + H_ROWS]
        shl     ecx, 8
        call    .Lcopy
        mov     rsi, r13
        mov     ecx, [r15 + H_ROWS]
        shl     ecx, 9
        call    .Lcopy
        pop     rdx
        pop     rsi
        call    .Lapply
        test    eax, eax
        jnz     .Lbacktrack
        mov     [r14], si
        add     r14, 2
        jmp     .Lp2_drain

.Lbacktrack:                                    # the last guess was wrong: that edge is OFF
        mov     eax, [r15 + H_DEPTH]
        test    eax, eax
        jz      .Lerr_nosol
        dec     eax
        mov     [r15 + H_DEPTH], eax
        lea     r9, [r15 + META]
        mov     ebp, [r9 + rax*8]
        movzx   r8d, word ptr [r9 + rax*8 + 4]  # the cell and the edge of that guess
        movzx   r11d, byte ptr [r9 + rax*8 + 6]
        imul    rax, rax, SNAP_SIZE
        lea     rsi, [r15 + SNAP + rax]
        mov     rdi, r12
        mov     ecx, [r15 + H_ROWS]
        shl     ecx, 8
        call    .Lcopy                          # cells, then other[] right after them
        mov     rdi, r13
        mov     ecx, [r15 + H_ROWS]
        shl     ecx, 9
        call    .Lcopy
        mov     esi, r8d
        lea     edx, [r11 + 4]                  # the same edge, OFF
        lea     r14, [r15 + WORK]               # whatever was queued is void
        mov     rbx, r14
        call    .Lapply
        test    eax, eax
        jnz     .Lbacktrack
        mov     [r14], si
        add     r14, 2
        jmp     .Lp2_drain

.Lp2_done:
        call    .Lscore
        mov     rdi, [rsp + 8]
        mov     [rdi], rax
        xor     eax, eax
.Lret:
        vzeroupper
        add     rsp, 160
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.Lerr_shape:  mov eax, 1
              jmp .Lret
.Lerr_nosol_v: vzeroupper
.Lerr_nosol:  mov eax, 2
              jmp .Lret
.Lerr_depth:  mov eax, 3
              jmp .Lret

        ENDED   0, a, r8d, r8w, r8, r9d, r9
        ENDED   1, a, r10d, r10w, r10, r11d, r11
        ENDED   2, a, ecx, cx, rcx, edx, rdx
        ENDED   3, a, esi, si, rsi, edi, rdi
        ENDED   4, a, ebx, bx, rbx, ebp, rbp
        ENDED   5, a, r12d, r12w, r12, r13d, r13
        ENDED   0, b, r9d, r9w, r9, r8d, r8
        ENDED   1, b, r11d, r11w, r11, r10d, r10
        ENDED   2, b, edx, dx, rdx, ecx, rcx
        ENDED   3, b, edi, di, rdi, esi, rsi
        ENDED   4, b, ebp, bp, rbp, ebx, rbx
        ENDED   5, b, r13d, r13w, r13, r12d, r12
        .size   day09_solve, .-day09_solve


# .Ldrain: pop cells until the work stack is empty, applying the degree rule to each.
# eax = 0, or 1 on a contradiction (the stack is then left as it is).
.Ldrain:
        cmp     rbx, r14
        je      .Ldrain_done
        movzx   esi, word ptr [rbx]
        add     rbx, 2
        movzx   ecx, byte ptr [r12 + rsi]
        movzx   ecx, byte ptr [r15 + DTAB + rcx]  # the bits that follow
        test    ecx, ecx
        jz      .Ldrain
        cmp     ecx, 0xff
        je      .Ldrain_contra
.Ldrain_bits:
        tzcnt   edx, ecx
        blsr    ecx, ecx
        call    .Lapply
        test    eax, eax
        jnz     .Ldrain_contra
        test    ecx, ecx
        jnz     .Ldrain_bits
        jmp     .Ldrain
.Ldrain_done:
        lea     rbx, [r15 + WORK]               # empty: start the queue over
        mov     r14, rbx
        xor     eax, eax
        ret
.Ldrain_contra:
        mov     eax, 1
        ret


# .Lapply: decide edge edx (bit 0-3: ON up/right/down/left, 4-7: the same edges OFF)
# of cell esi.  Sets the bit here and its mirror in the neighbour, pushes the
# neighbour if the degree rule now has something for it, and in phase 1 (part 2) for
# an ON edge keeps live and the chain ends and applies the single-loop rule.
# eax = 0, or 1 if the edge closed a loop before the last edge.  Keeps esi, edx, ecx.
.Lapply:
        movzx   eax, byte ptr [r12 + rsi]
        bts     eax, edx
        mov     [r12 + rsi], al
        mov     r9d, esi
        add     r9d, [r15 + H_DELTA + rdx*4]    # the neighbour
        movzx   r11d, byte ptr [r12 + r9]
        mov     r10d, edx
        xor     r10d, 2                         # the same edge seen from there
        bts     r11d, r10d
        mov     [r12 + r9], r11b
        cmp     byte ptr [r15 + DTAB + r11], 0
        je      .Lapply_nopush
        mov     [r14], r9w
        add     r14, 2
.Lapply_nopush:
        test    edx, 4
        jnz     .Lapply_ok                      # an OFF edge: that is all
        cmp     dword ptr [r15 + H_PHASE], 0
        je      .Lapply_ok                      # part 1: the chains are rebuilt later
        inc     ebp
        # far end of the chain through each cell: the cell itself if this is its first
        # live edge, else the recorded other end (it was an end until now)
        and     eax, 15
        movzx   r10d, word ptr [r13 + rsi*2]
        blsr    edi, eax                        # one ON bit: this is its first live edge
        cmovz   r10d, esi                       # far_x
        and     r11d, 15
        movzx   r8d, word ptr [r13 + r9*2]
        blsr    edi, r11d
        cmovz   r8d, r9d                        # far_n
        cmp     r10d, r9d                       # the neighbour is our own far end:
        je      .Lapply_close                   #   this edge closes a loop
        mov     [r13 + r10*2], r8w
        mov     [r13 + r8*2], r10w
        lea     edi, [rbp + 1]
        cmp     edi, [r15 + H_NCELLS]
        je      .Lapply_ok                      # the next edge is the last: may close
        mov     edi, r8d                        # .Lcheck_ends, its common case inline:
        sub     edi, r10d                       #   the two ends are far apart
        lea     eax, [rdi + 256]
        cmp     eax, 512
        jbe     .Lce_near                       # (returns eax = 0)
.Lapply_ok:
        xor     eax, eax
        ret
.Lapply_close:
        xor     eax, eax
        cmp     ebp, [r15 + H_NCELLS]
        sete    al
        xor     al, 1                           # fine only as the very last edge
        ret

# .Lcheck_ends: r10d and r8d are the two ends of one chain.  If they are adjacent and
# the edge between them is undecided it goes OFF, both cells pushed.
# Returns eax = 0.  Clobbers edi, r11.  Keeps r8, r10, rsi, rdx, rcx, r9.
.Lcheck_ends:
        mov     edi, r8d
        sub     edi, r10d                       # far_n - far_x
.Lce_near:
        mov     eax, 1                          # +1: to the right
        cmp     edi, 1
        je      .Lce_dir
        mov     eax, 3                          # -1: to the left
        cmp     edi, -1
        je      .Lce_dir
        mov     eax, 2                          # +256: below
        cmp     edi, 256
        je      .Lce_dir
        mov     eax, 0                          # -256: above
        cmp     edi, -256
        jne     .Lce_ret
.Lce_dir:
        movzx   edi, byte ptr [r12 + r10]
        mov     r11d, edi
        shr     r11d, 4
        or      r11d, edi
        bt      r11d, eax
        jc      .Lce_ret                        # already decided
        add     eax, 4
        bts     edi, eax
        mov     [r12 + r10], dil
        xor     eax, 2
        movzx   edi, byte ptr [r12 + r8]
        bts     edi, eax
        mov     [r12 + r8], dil
        mov     [r14], r10w
        mov     [r14 + 2], r8w
        add     r14, 4
.Lce_ret:
        xor     eax, eax
        ret


# .Lcopy: rcx bytes (a multiple of 256) from rsi to rdi.  Clobbers rcx, rsi, rdi, ymm0-3.
.Lcopy:
        vmovdqu ymm0, [rsi]
        vmovdqu ymm1, [rsi + 32]
        vmovdqu ymm2, [rsi + 64]
        vmovdqu ymm3, [rsi + 96]
        vmovdqu [rdi], ymm0
        vmovdqu [rdi + 32], ymm1
        vmovdqu [rdi + 64], ymm2
        vmovdqu [rdi + 96], ymm3
        sub     rsi, -128
        sub     rdi, -128
        sub     ecx, 128
        jnz     .Lcopy
        vzeroupper
        ret


# .Lscore: rax = sum over cells of time[piece] * (1 + row + 1000 col), where a cell
# whose ON nibble is not yet a pair contributes nothing.  Per 32-cell chunk a vpermb
# turns the ON nibble into the piece's time t (a signed byte), and two AVX-512 VNNI
# vpdpbusd accumulate, four bytes per dword, A = sum t (1 + row) against a broadcast
# row byte and C = sum t col against the column bytes; the answer is A + 1000 C.
# (EVEX only: ymm16-ymm23, Zen 4 has AVX512-VNNI but not the VEX AVX-VNNI.)
# Clobbers rsi, rcx, r8, r9, ymm16-23.
.Lscore:
        vmovdqu64 ymm16, [rip + .Ltime_tab]     # ON nibble -> t, twice (bit 4 ignored)
        vmovdqu64 ymm17, [rip + .Lcol32]        # 0..31
        mov     ecx, 32
        vpbroadcastb ymm18, ecx
        vpxord  ymm19, ymm19, ymm19             # A
        vpxord  ymm20, ymm20, ymm20             # C
        lea     rsi, [r12 + 256 + 1]
        mov     r8d, [r15 + H_H]
        mov     r9d, 1                          # 1 + row
.Lsrow:
        vpbroadcastb ymm21, r9d
        vmovdqa64 ymm22, ymm17                  # column of each lane
        xor     ecx, ecx
.Lschunk:
        vmovdqu64 ymm23, [rsi + rcx]
        vpermb  ymm23, ymm23, ymm16             # time of the piece, 0 if undecided
        vpdpbusd ymm19, ymm21, ymm23
        vpdpbusd ymm20, ymm22, ymm23
        vpaddb  ymm22, ymm22, ymm18
        add     ecx, 32
        cmp     ecx, [r15 + H_W]
        jb      .Lschunk
        add     rsi, 256
        inc     r9d
        dec     r8d
        jnz     .Lsrow
        vextracti32x4 xmm21, ymm19, 1
        vpaddd  xmm19, xmm19, xmm21
        vextracti32x4 xmm22, ymm20, 1
        vpaddd  xmm20, xmm20, xmm22
        vpshufd xmm21, xmm19, 0xee
        vpaddd  xmm19, xmm19, xmm21
        vpshufd xmm22, xmm20, 0xee
        vpaddd  xmm20, xmm20, xmm22
        vpshufd xmm21, xmm19, 0x55
        vpaddd  xmm19, xmm19, xmm21
        vpshufd xmm22, xmm20, 0x55
        vpaddd  xmm20, xmm20, xmm22
        vmovd   eax, xmm19
        vmovd   ecx, xmm20
        imul    rcx, rcx, 1000
        add     rax, rcx
        ret


        .globl  day09_free
        .type   day09_free, @function
# void day09_free(void *h)
day09_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day09_free, .-day09_free


        .section .rodata
        .p2align 5
# cell byte (ON nibble | OFF nibble << 4) -> bits to add; 0xff = contradiction
.Ltable:
        .byte   0x00, 0x00, 0x00, 0xc0, 0x00, 0xa0, 0x90, 0xff, 0x00, 0x60, 0x50, 0xff, 0x30, 0xff, 0xff, 0xff
        .byte   0x00, 0xff, 0x00, 0xff, 0x00, 0xff, 0x80, 0xff, 0x00, 0xff, 0x40, 0xff, 0x20, 0xff, 0xff, 0xff
        .byte   0x00, 0x00, 0xff, 0xff, 0x00, 0x80, 0xff, 0xff, 0x00, 0x40, 0xff, 0xff, 0x10, 0xff, 0xff, 0xff
        .byte   0x0c, 0xff, 0xff, 0xff, 0x08, 0xff, 0xff, 0xff, 0x04, 0xff, 0xff, 0xff, 0x00, 0xff, 0xff, 0xff
        .byte   0x00, 0x00, 0x00, 0x80, 0xff, 0xff, 0xff, 0xff, 0x00, 0x20, 0x10, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x0a, 0xff, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02, 0xff, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x09, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x00, 0x00, 0x00, 0x40, 0x00, 0x20, 0x10, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x06, 0xff, 0x04, 0xff, 0x02, 0xff, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x05, 0x04, 0xff, 0xff, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0x03, 0x02, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        .byte   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
# ON nibble (index bits 0-3; bit 4 ignored) -> the OFF bits the degree rule adds: the
# three edges not ON when two are
.Lon_tab:
        .irp    rep, 0, 1
        .byte   0x00, 0x00, 0x00, 0xc0, 0x00, 0xa0, 0x90, 0xff, 0x00, 0x60, 0x50, 0xff, 0x30, 0xff, 0xff, 0xff
        .endr
# OFF nibble -> the ON bits it adds: the edges not OFF when two are
.Loff_tab:
        .irp    rep, 0, 1
        .byte   0x00, 0x00, 0x00, 0x0c, 0x00, 0x0a, 0x09, 0xff, 0x00, 0x06, 0x05, 0xff, 0x03, 0xff, 0xff, 0x00
        .endr
# (c ^ c >> 4) & 15 -> cell byte:  '#'->1  'F'->2  '7'->4  'L'->8  '|'->b  '.'->c  'J'->e  '-'->f
.Linit_tab:
        .byte   0x00, 0xf0, 0x90, 0x00, 0x30, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x00, 0xa0, 0x00, 0x00, 0x60, 0x50
# the same index -> the character it must have been
.Lchar_tab:
        .byte   0x00, '#',  'F',  0x00, '7',  0x00, 0x00, 0x00, 'L',  0x00, 0x00, '|',  '.',  0x00, 'J',  '-'
# ON nibble (up 1, right 2, down 4, left 8) -> print time of that piece
.Ltime_tab:
        .irp    rep, 0, 1
        .byte   0, 0, 0, 11, 0, 2, 5, 0, 0, 13, 3, 0, 7, 0, 0, 0
        .endr
.Lcol32:
        .irp    j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .byte   \j
        .endr
.Ldelta:
        .int    -256, 1, 256, -1                # up, right, down, left
# ON nibble -> the sum of the steps of its (one or two) edges; a walk arriving from prev
# at a cell continues to 2 cell + sum - prev (the edge not arrived by), the cell itself
# at an end
.Lramp:
        .irp    j, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .short  2*\j
        .endr
.Lsum_tab:
        .irp    rep, 0, 1
        .short  0, -256, 1, -255, 256, 0, 257, 0, -1, -257, 0, 0, 255, 0, 0, 0
        .endr
# ON nibble -> number of live edges
.Lpop_tab:
        .byte   0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
.Lcf0:    .byte 0xf0
.Lc0f:    .byte 0x0f
.Lc01:    .byte 0x01
.Lc02:    .byte 0x02
.Lc11:    .byte 0x11
.Lc44:    .byte 0x44
.Lc22:    .byte 0x22
.Lc88:    .byte 0x88
.Lccc:    .byte 0xcc
.Lchash:  .byte '#'

        .section .note.GNU-stack,"",@progbits
