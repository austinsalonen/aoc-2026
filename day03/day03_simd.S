# day03_simd.S -- AVX-512 kernels for "Day 3: Foggy Forest" (both parts),
# tuned for AMD Zen 4 (Ryzen 7 255).
#
# Algorithm
# ---------
# Every square is determined by one of its two diagonals.  For a diagonal
# with endpoints A=(ax,ay) and C=(cx,cy) the other two corners are
#     B = ((ax+cx-dy)/2, (ay+cy+dx)/2)     dx = cx-ax, dy = cy-ay
#     D = ((ax+cx+dy)/2, (ay+cy-dx)/2)
# In rotated coordinates p = x+y, q = x-y this collapses to
#     B : p = cx + ay,  q = ax - cy
#     D : p = ax + cy,  q = cx - ay
# so for a FIXED A and a FIXED row cy, "B is a tree" for every cx at once is
# a single row of a rotated bitmap (the q = ax-cy row of RTq, bits indexed by
# p) shifted right by ay, and "D is a tree" is the p = ax+cy row of RTp (bits
# indexed by q) shifted by a constant that depends only on ay.  Per (tree,
# row) the kernel needs
#     X = RTq[ax-cy] >> ay  &  RTp[ax+cy] >> (H+7-ay)  &  row[cy]
# and popcount(X) is the number of squares whose diagonal starts at A and
# ends in row cy.  X is almost always zero, so the loop only ORs the X's of
# 4 rows x K trees together and tests once; popcounts happen on the rare hit
# path.  Parity needs no handling: the rotated bitmaps have no bit where p
# and q differ in parity.
#
# Each square has two diagonals, and exactly one of them (oriented upward)
# has cx > ax, so X is also ANDed with the mask "cx > ax" and every square is
# counted exactly once.  A square is axis-aligned iff its diagonal has
# dx == dy, i.e. the hit bit sits at cx = ax + (cy-ay); that is part 1.
#
# Trees of the same input row share ay and therefore the row[] stream; they
# are processed in lock-step groups of 4, 2 or 1 (see day03_count_squares).
# vpternlogd folds B & D & hm into one instruction per tree and the row[] AND
# plus the OR across trees into one more per row, so a (tree, row) pair costs
# one load and one load-op.  The loop is bound by Zen 4's two vector loads
# per cycle.
#
# Shifts and the window
# ---------------------
# All three operands are read through the same 256-bit window starting at
# bit 8*(ay>>3) of p, so window bit w is column cx = w - b, b = ay & 7:
#   RTq   unaligned load at byte ay>>3 of the row, no bit shift at all;
#   row[] stored in 8 variants, variant b = row << b (32-byte rows);
#   RTp   needs >> s, s = H+7-ay-b: byte part by the load offset, bit part
#         s & 7 = (H-1-2b) & 7 from 4 pre-shifted variants (b, b+4 agree).
# The RTq table is indexed by (H-1-q) so that it advances with increasing cy;
# H-1-q goes negative when W > H, so bt has MAXDIM rows of headroom.
# Input rows are visited in phases ay = 0, 8, 16, ..; 1, 9, ..; so that
# consecutive rows use the same variants and their table rows stay in L1.
#
# struct grid layout (shared with day03_solve.c):
#    0  const uint8_t *buf
#    8  int64_t W
#   16  int64_t H
#   24  uint8_t *rows      8 variants * (MAXDIM+8) rows * 32 bytes : row bitmap << b
#   32  uint8_t *bt        TBLROWS * 64 (+slack, MAXDIM rows of headroom before) : RTq by H-1-q
#   40  uint8_t *dt        8 variant slots * TBLROWS * 64 (+slack) : RTp by p, bit q+H+7
#   48  const uint8_t *hm  HMROWS * 32 bytes : hm[k] has bits >= k set
#   56  int32_t *xs        x of every tree, row-major order
#   64  int64_t n
#   72  int64_t part1
#   80  int64_t part2
#   88  int32_t *rs        H+1 entries : index of the first tree of row y

        .intel_syntax noprefix
        .text

        .set G_BUF,   0
        .set G_W,     8
        .set G_H,    16
        .set G_ROWS, 24
        .set G_BT,   32
        .set G_DT,   40
        .set G_HM,   48
        .set G_XS,   56
        .set G_N,    64
        .set G_PART1,72
        .set G_PART2,80
        .set G_RS,   88

        .set TBLROWS, 336             # >= W+H-1+8 for W,H <= 160
        .set TBLSZ,   TBLROWS*64      # bytes per shift variant
        .set RVSZ,    168*32          # bytes per rows[] variant (H+8 rows of 32)

# ---------------------------------------------------------------------------
# void day03_parse_grid(struct grid *g)
#   Builds rows[], RTq, RTp (variant 0), xs/rs/n, then the 4 RTp variants
#   and the 7 shifted rows[] variants.
#   The input buffer must have >= 64 readable bytes past every row's end
#   (the loader pads it with 256).
# ---------------------------------------------------------------------------
        .globl  day03_parse_grid
        .type   day03_parse_grid, @function
day03_parse_grid:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15

        mov     rbp, rdi
        mov     r9,  [rbp + G_W]
        mov     r10, [rbp + G_H]

        # ---- zero the rows that ever get bits: RTq rows H-W .. 2H-2 (row
        # H-1-x+y goes below 0 when W > H; the loader leaves MAXDIM rows of
        # headroom in front of bt) and RTp rows 0 .. W+H-2.  rows[] needs no
        # clearing: the scan rewrites every word that can hold a tree, and its
        # padding is never written.
        vpxord  zmm0, zmm0, zmm0
        lea     rcx, [r9 + r10 - 1]
        shl     rcx, 6                        # bytes of rows used per table
        mov     rax, r10
        sub     rax, r9
        shl     rax, 6                        # 64*(H-W)
        mov     rdi, [rbp + G_BT]
        add     rdi, rax
        mov     rsi, [rbp + G_DT]
        add     rcx, rdi
        sub     rsi, rdi
2:      vmovdqa64 [rdi], zmm0
        vmovdqa64 [rdi + rsi], zmm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      2b

        # ---- scan the input, 64 bytes per compare (vpcmpeqb into a mask) ----
        # The grid fields the loop needs are copied to the stack so that rbp
        # can hold the constant 1 for shlx.
        sub     rsp, 32
        mov     rax, [rbp + G_RS]
        mov     [rsp], r9                     # W
        mov     [rsp + 8], r10                # H
        mov     [rsp + 16], rax               # rs
        mov     r12, [rbp + G_XS]             # &xs[n]
        mov     [rsp + 24], r12               # xs
        mov     rsi, [rbp + G_BUF]            # input row pointer
        mov     r15, [rbp + G_ROWS]           # rows[y]
        lea     r13, [r10 - 1]
        shl     r13, 6
        add     r13, [rbp + G_BT]             # RTq row H-1+y (minus 64x per tree)
        mov     r8,  [rbp + G_DT]             # RTp row y     (plus 64x per tree)
        lea     rdi, [r10 + 7]                # H+7-y: RTp bit = x + this
        push    rbp
        mov     ebp, 1
        vpbroadcastb zmm15, byte ptr [rip + hash_byte]

        xor     ebx, ebx                      # y
.Lrow:
        mov     rax, r12
        sub     rax, [rsp + 32]
        shr     rax, 2                        # n
        mov     rcx, [rsp + 24]
        mov     [rcx + rbx*4], eax            # rs[y] = n
        cmp     rbx, [rsp + 16]
        jge     .Lrows_done
        xor     ecx, ecx                      # xbase
.Lchunk:
        vpcmpeqb k1, zmm15, [rsi + rcx]       # 64 input bytes == '#'
        kmovq   rax, k1
        mov     rdx, [rsp + 8]
        sub     rdx, rcx                      # W - xbase
        bzhi    rax, rax, rdx                 # drop bits past the row end
        mov     rdx, rcx
        shr     rdx, 3
        mov     [r15 + rdx], rax              # rows[y] bits [xbase, xbase+64)
        test    rax, rax
        jz      .Lnext_chunk
.Lbits:
        tzcnt   rdx, rax
        add     edx, ecx                      # x
        mov     [r12], edx                    # xs[n] = x
        add     r12, 4
        mov     r9, rdx
        shl     r9, 6                         # 64x
        lea     r10d, [rdx + rbx]             # p = x+y
        add     edx, edi                      # x-y+H+7
        mov     r11, r13
        sub     r11, r9                       # RTq row H-1-x+y
        add     r9, r8                        # RTp row x+y
        shlx    r14d, ebp, r10d               # dword-wide read-modify-write
        shr     r10d, 5
        or      [r11 + r10*4], r14d           # RTq: bit p
        shlx    r14d, ebp, edx
        shr     edx, 5
        or      [r9 + rdx*4], r14d            # RTp: bit x-y+H+7
        blsr    rax, rax
        jnz     .Lbits
.Lnext_chunk:
        add     rcx, 64
        cmp     rcx, [rsp + 8]
        jb      .Lchunk
        add     rsi, [rsp + 8]
        inc     rsi                           # next input row (W + '\n')
        add     r15, 32
        add     r13, 64
        add     r8,  64
        dec     rdi
        inc     rbx
        jmp     .Lrow
.Lrows_done:
        pop     rbp
        add     rsp, 32
        sub     r12, [rbp + G_XS]
        shr     r12, 2
        mov     [rbp + G_N], r12
        mov     r10, [rbp + G_H]

        # ---- RTp variants.  The B stream reads RTq at byte offset ay>>3 with
        # no bit shift.  The D stream needs RTp >> s with s = H+7-ay-b, b = ay&7,
        # whose low three bits (H-1-2b) & 7 take only four values (b and b+4
        # agree), so only those four variants are built: per row one load,
        # one load 8 bytes on (the next qword lanes) and one vpshrdvq funnel
        # shift (AVX512-VBMI2) per variant.
        lea     rax, [r10 - 1 - 2*0]
        and     eax, 7
        vpbroadcastq zmm3, rax                # shift count
        imul    rax, rax, TBLSZ
        mov     r12, rax                      # variant offset
        lea     rax, [r10 - 1 - 2*1]
        and     eax, 7
        vpbroadcastq zmm4, rax                # shift count
        imul    rax, rax, TBLSZ
        mov     r13, rax                      # variant offset
        lea     rax, [r10 - 1 - 2*2]
        and     eax, 7
        vpbroadcastq zmm5, rax                # shift count
        imul    rax, rax, TBLSZ
        mov     r14, rax                      # variant offset
        lea     rax, [r10 - 1 - 2*3]
        and     eax, 7
        vpbroadcastq zmm6, rax                # shift count
        imul    rax, rax, TBLSZ
        mov     r15, rax                      # variant offset
        mov     rsi, [rbp + G_DT]
        mov     r11, [rbp + G_W]
        add     r11, r10
        dec     r11
        shl     r11, 6                        # rows used: W+H-1
        add     r11, rsi
5:      vmovdqu64 zmm0, [rsi]
        vmovdqu64 zmm1, [rsi + 8]
        vmovdqa64 zmm2, zmm0
        vpshrdvq  zmm2, zmm1, zmm3
        vmovdqa64 [rsi + r12], zmm2
        vmovdqa64 zmm2, zmm0
        vpshrdvq  zmm2, zmm1, zmm4
        vmovdqa64 [rsi + r13], zmm2
        vmovdqa64 zmm2, zmm0
        vpshrdvq  zmm2, zmm1, zmm5
        vmovdqa64 [rsi + r14], zmm2
        vmovdqa64 zmm2, zmm0
        vpshrdvq  zmm2, zmm1, zmm6
        vmovdqa64 [rsi + r15], zmm2
        add     rsi, 64
        cmp     rsi, r11
        jb      5b

        # ---- row variants: rows[] variant b = rows << b, b = 1..7 (bit cx of
        # row cy lands at window position cx + b, matching RTq read at ay>>3).
        vpxor   xmm7, xmm7, xmm7
        mov     rsi, [rbp + G_ROWS]
        mov     r11, r10
        shl     r11, 5
        add     r11, rsi
7:      vmovdqa   ymm0, [rsi]
        valignq   ymm1, ymm0, ymm7, 3         # qword lanes moved up one
        .irp    b, 1, 2, 3, 4, 5, 6, 7
        vpshldq   ymm2, ymm0, ymm1, \b
        vmovdqa   [rsi + \b*RVSZ], ymm2
        .endr
        add     rsi, 32
        cmp     rsi, r11
        jb      7b

        vzeroupper
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
        .size   day03_parse_grid, .-day03_parse_grid

# ---------------------------------------------------------------------------
# Counting rule.  Each square has two diagonals; oriented upward (C above A,
# or same row with C to the right) exactly one of them has cx > ax.  So each
# tree's hits are ANDed with hm[ax+1] (bits cx > ax) and every square is
# counted exactly once, axis-aligned ones included.
#
# Loop structure.  All trees of one input row share ay, hence the same row[]
# stream, the same shift variants and the same cy range.  They are processed
# K at a time in lock-step (K = 4, 2 or 1).  The hot loop only has to decide
# "is there any hit at all in these J rows", so it does not form X per tree:
#     acc_j = OR_k (B_k & D_k)          one load + one vpternlogd per tree
#     any   = OR_j (acc_j & row[j])     one vpternlogd (mem operand) per row
# and the hm[ax+1] mask moves to the hit path, which recomputes the exact
# X = B & D & row & hm per (tree, row).  Dropping hm costs some extra trips
# into the hit path (the other diagonal of each square), but row cy = ay
# would hit on every tree (A itself is B, D and row), so that row is peeled
# and handled with hm before the loop starts.
#
# Register use inside the loops:
#   rbp grid   r15 first tree of the group   r14 n
#   rcx = 32*(cy-ay): rows[] offset, tables at rcx*2   r10 end offset
#   rdx row[] stream                     B streams: rsi r8 r9 r11
#   [rsp+32+8k] = ax of tree k           D streams: rdi r12 r13 rbx
#   ymm10+k = hm[ax_k + 1]
# ---------------------------------------------------------------------------

# Hit path for one X register (tree k of the group, row offset j).
        .macro HITROW reg, k, j
        vptest  \reg, \reg
        jz      .Lhr\@
        vpopcntq ymm1, \reg                             # AVX512-VPOPCNTDQ
        vpaddq  ymm14, ymm14, ymm1                       # part 2, per lane
        # axis-aligned square iff the hit is at cx = ax + t, t = cy - ay,
        # i.e. window bit k = ax + b + t:  X & hm[k] & ~hm[k+1]
        mov     rax, rcx
        shr     rax, 5
        add     rax, \j
        add     rax, [rsp + 32 + 8*\k]                   # ax + b + t
        shl     rax, 5
        add     rax, [rbp + G_HM]
        vmovdqa ymm1, [rax]
        vpternlogd ymm1, \reg, [rax + 32], 0x40          # A & B & ~C
        vpopcntq ymm1, ymm1
        vpaddq  ymm15, ymm15, ymm1                       # part 1, per lane
.Lhr\@:
        .endm

# Exact X = B & D & row & hm for tree k (streams breg/dreg) at row j, then HITROW.
        .macro HITX j, k, breg, dreg
        vmovdqu    ymm0, [\breg + rcx*2 + 64*\j]
        vpand      ymm0, ymm0, [\dreg + rcx*2 + 64*\j]
        vpternlogd ymm0, ymm1\k, [rdx + rcx + 32*\j], 0x80   # A & B & C
        HITROW     ymm0, \k, \j
        .endm

# All K trees of the group at row j.
        .macro HITJ j, K
        HITX    \j, 0, rsi, rdi
        .if \K >= 2
        HITX    \j, 1, r8,  r12
        .endif
        .if \K >= 4
        HITX    \j, 2, r9,  r13
        HITX    \j, 3, r11, rbx
        .endif
        .endm

# Row j had some hit (Y_j != 0): find which trees.
        .macro HITY yreg, j, K
        vptest  \yreg, \yreg
        jz      .Lhy\@
        HITJ    \j, \K
.Lhy\@:
        .endm

# dst = row[j] & OR over the K trees of (B_k & D_k & hm_k)   (t1-t3 scratch)
        .macro ACC dst, t1, t2, t3, j, K
        vmovdqu    \dst, [rsi + rcx*2 + 64*\j]
        vpternlogd \dst, ymm10, [rdi + rcx*2 + 64*\j], 0x80    # A & B & C
        .if \K == 1
        vpand      \dst, \dst, [rdx + rcx + 32*\j]
        .endif
        .if \K == 2
        vmovdqu    \t1, [r8 + rcx*2 + 64*\j]
        vpternlogd \t1, ymm11, [r12 + rcx*2 + 64*\j], 0x80
        vpternlogd \dst, \t1, [rdx + rcx + 32*\j], 0xA8    # (A | B) & C
        .endif
        .if \K == 4
        vmovdqu    \t1, [r8 + rcx*2 + 64*\j]
        vpternlogd \t1, ymm11, [r12 + rcx*2 + 64*\j], 0x80
        vmovdqu    \t2, [r9 + rcx*2 + 64*\j]
        vpternlogd \t2, ymm12, [r13 + rcx*2 + 64*\j], 0x80
        vmovdqu    \t3, [r11 + rcx*2 + 64*\j]
        vpternlogd \t3, ymm13, [rbx + rcx*2 + 64*\j], 0x80
        vpternlogd \dst, \t1, \t2, 0xFE                      # A | B | C
        vpternlogd \dst, \t3, [rdx + rcx + 32*\j], 0xA8
        .endif
        .endm

# Peeled row cy = ay, then the J = 4 rows per iteration loop for K trees.
        .macro GROUP K
        # D = ((ax+cx+t)/2, ..) must have x <= W-1 and cx > ax, so only rows
        # t < 2*(W-1-ax) can hit; ax of tree 0 is the smallest in the group.
        mov     rax, [rbp + G_W]
        dec     rax
        add     rax, [rsp + 80]
        sub     rax, [rsp + 32]                          # W-1-ax0
        shl     rax, 6                                   # 32 * 2*(W-1-ax0)
        cmp     rax, r10
        cmovb   r10, rax
        mov     [rsp + 64], r10
        xor     ecx, ecx
        HITJ    0, \K
        mov     ecx, 32
        cmp     rcx, r10
        jae     .Lg\K\()_done
.Lg\K\()_loop:
        ACC        ymm2, ymm6, ymm7, ymm8, 0, \K
        ACC        ymm3, ymm6, ymm7, ymm8, 1, \K
        ACC        ymm4, ymm6, ymm7, ymm8, 2, \K
        ACC        ymm5, ymm6, ymm7, ymm8, 3, \K
        vpor       ymm6, ymm2, ymm3
        vpternlogd ymm6, ymm4, ymm5, 0xFE
        vptest     ymm6, ymm6
        jnz        .Lg\K\()_hit
.Lg\K\()_next:
        add     rcx, 128
        cmp     rcx, r10
        jb      .Lg\K\()_loop
.Lg\K\()_done:
        add     r15, \K
        jmp     .Ltree
.Lg\K\()_hit:
        HITY    ymm2, 0, \K
        HITY    ymm3, 1, \K
        HITY    ymm4, 2, \K
        HITY    ymm5, 3, \K
        jmp     .Lg\K\()_next
        .endm

# Set up tree k of the group: rax -> xs[i], r8 = ay.  Writes its B/D stream
# pointers, saves ax on the stack and loads its hm mask.
        .macro TREE k, breg, dreg, hmreg
        movsxd  r10, dword ptr [rax + 4*\k]
        shl     r10, 6
        lea     \dreg, [rdi + r10]
        mov     \breg, rsi
        sub     \breg, r10
        shr     r10, 6
        add     r10, rcx                                 # ax + b
        mov     [rsp + 32 + 8*\k], r10
        shl     r10, 5
        add     r10, [rbp + G_HM]
        vmovdqa \hmreg, [r10 + 32]                      # hm[ax+b+1]
        .endm

# ---------------------------------------------------------------------------
# void day03_count_squares(struct grid *g)
#   Writes g->part1 and g->part2.
# ---------------------------------------------------------------------------
        .globl  day03_count_squares
        .type   day03_count_squares, @function
day03_count_squares:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 88                       # [0,32) spill, [32,64) ax+b [4], [64] rend, [72] ay, [80] b

        mov     rbp, rdi
        vpxor   xmm14, xmm14, xmm14               # part 2 lane counts
        vpxor   xmm15, xmm15, xmm15               # part 1 lane counts
        xor     eax, eax                      # ay = 0, phase 0
        jmp     .Lrow_chk
        # Input rows are visited phase by phase, ay = ph, ph+8, ph+16, ...
        # All rows of one phase use the same shift variant of both tables,
        # so their (overlapping) table rows stay in L1 from one input row
        # to the next.  In plain row order every row switches variants and
        # most table loads come from L2.
.Lrow_next:
        mov     rax, [rsp + 72]
        add     rax, 8
.Lrow_chk:
        cmp     rax, [rbp + G_H]
        jl      .Lrow_have
        and     eax, 7
        inc     eax                           # next phase
        cmp     eax, 8
        jb      .Lrow_chk
        jmp     .Ltrees_done
.Lrow_have:
        mov     [rsp + 72], rax
        mov     rcx, [rbp + G_RS]
        movsxd  r15, dword ptr [rcx + rax*4]      # first tree of row ay
        movsxd  r14, dword ptr [rcx + rax*4 + 4]  # end of row ay
.Ltree:
        cmp     r15, r14
        jge     .Lrow_next
        mov     r8, [rsp + 72]                # ay
        # K = 4, 2 or 1 trees of this row in lock-step
        mov     r9, r14
        sub     r9, r15
        mov     r11d, 4
        cmp     r9, 4
        jge     2f
        mov     r11d, 2
        cmp     r9, 2
        jge     2f
        mov     r11d, 1
2:
        mov     r9, r8
        and     r9d, 7                        # b = ay & 7
        mov     [rsp + 80], r9
        # rdx = rows[] variant b + ay*32, r10 = end offset
        imul    rdx, r9, RVSZ
        mov     rax, r8
        shl     rax, 5
        add     rdx, rax
        add     rdx, [rbp + G_ROWS]
        mov     r10, [rbp + G_H]
        sub     r10, r8
        shl     r10, 5
        # rsi = bt + (ay>>3) + (H-1+ay)*64      (minus ax*64 per tree)
        mov     rax, r8
        shr     rax, 3
        add     rax, [rbp + G_BT]
        mov     rsi, [rbp + G_H]
        dec     rsi
        add     rsi, r8
        shl     rsi, 6
        add     rsi, rax
        # rdi = dt + (s&7)*TBLSZ + (s>>3) + ay*64, s = H+7-ay-b   (plus ax*64 per tree)
        mov     rax, [rbp + G_H]
        add     rax, 7
        sub     rax, r8
        sub     rax, r9                       # s
        mov     rdi, rax
        and     edi, 7
        imul    rdi, rdi, TBLSZ
        shr     rax, 3
        add     rdi, rax
        add     rdi, [rbp + G_DT]
        mov     rax, r8
        shl     rax, 6
        add     rdi, rax
        # per-tree streams (tree 0 last: it reuses rsi/rdi in place)
        mov     [rsp + 64], r10
        mov     rax, [rbp + G_XS]
        lea     rax, [rax + r15*4]
        mov     rcx, [rsp + 80]               # b
        cmp     r11d, 1
        je      .Lk1
        cmp     r11d, 2
        je      .Lk2
        TREE    3, r11, rbx, ymm13
        TREE    2, r9,  r13, ymm12
        TREE    1, r8,  r12, ymm11
        TREE    0, rsi, rdi, ymm10
        mov     r10, [rsp + 64]
        GROUP   4
.Lk2:
        TREE    1, r8,  r12, ymm11
        TREE    0, rsi, rdi, ymm10
        mov     r10, [rsp + 64]
        GROUP   2
.Lk1:
        TREE    0, rsi, rdi, ymm10
        mov     r10, [rsp + 64]
        GROUP   1

.Ltrees_done:
        vextracti128 xmm1, ymm14, 1
        vpaddq  xmm14, xmm14, xmm1
        vpshufd xmm1, xmm14, 0x4E
        vpaddq  xmm14, xmm14, xmm1
        vmovq   [rbp + G_PART2], xmm14
        vextracti128 xmm1, ymm15, 1
        vpaddq  xmm15, xmm15, xmm1
        vpshufd xmm1, xmm15, 0x4E
        vpaddq  xmm15, xmm15, xmm1
        vmovq   [rbp + G_PART1], xmm15
        vzeroupper
        add     rsp, 88
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
        .size   day03_count_squares, .-day03_count_squares


        .section .rodata
hash_byte: .byte '#'

        .section .note.GNU-stack,"",@progbits
