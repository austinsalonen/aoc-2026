# day03_simd.S -- AVX2 kernels for "Day 3: Foggy Forest" (both parts).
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
# indexed by q) shifted by a constant that depends only on ay.  The inner
# loop is therefore
#     X = RTq[ax-cy] >> ay  &  RTp[ax+cy] >> (H-1-ay)  &  row[cy]
# three 256-bit loads and two ANDs per (tree, row); popcount(X) is the number
# of squares whose diagonal starts at A and ends in row cy.  X is almost
# always zero, so several X's are OR-ed together and tested with one branch,
# and popcounts happen only on the rare hit path.  Parity needs no handling:
# the rotated bitmaps have no bit where p and q differ in parity.
#
# Each square has two diagonals, and exactly one of them (oriented upward)
# has cx > ax, so X is also ANDed with the mask "cx > ax" and every square is
# counted exactly once.  A square is axis-aligned iff its diagonal has
# dx == dy, i.e. the hit bit sits at cx = ax + (cy-ay); that is part 1.
#
# Trees of the same input row share ay and therefore the row[] stream; they
# are processed in lock-step groups of 4, 2 or 1 (see day03_count_squares), which
# cuts the loads per (tree, row) from 3 to 2.25.  The loop is load-bound.
#
# Shifts
# ------
# The byte part of a shift is free (unaligned load at +off), so each rotated
# bitmap is stored in 8 variants, variant b holding every row shifted right
# by b bits.  Rows are 64 bytes.  All three streams advance 64 bytes per cy,
# so one index register drives the loop.  The RTq table is indexed by
# (H-1-q) so that it, too, advances with increasing cy.
#
# struct grid layout (shared with day03.c):
#    0  const uint8_t *buf
#    8  int64_t W
#   16  int64_t H
#   24  uint8_t *rows      (H+8) rows * 64 bytes  : row bitmap, bit x of row y
#   32  uint8_t *bt        8 variants * TBLROWS * 64 (+slack) : RTq by H-1-q
#   40  uint8_t *dt        8 variants * TBLROWS * 64 (+slack) : RTp by p
#   48  const uint8_t *hm  256 * 32 bytes : hm[k] has bits >= k set
#   56  int32_t *xs
#   64  int32_t *ys
#   72  int64_t n
#   80  int64_t part1
#   88  int64_t part2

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
        .set G_YS,   64
        .set G_N,    72
        .set G_PART1,80
        .set G_PART2,88

        .set TBLROWS, 336             # >= W+H-1+8 for W,H <= 160
        .set TBLSZ,   TBLROWS*64      # bytes per shift variant

# ---------------------------------------------------------------------------
# void day03_parse_grid(struct grid *g)
#   Builds rows[], the unshifted (variant 0) rotated bitmaps, xs/ys/n, then
#   the 7 shifted variants of each rotated bitmap.
#   The input buffer must have >= 64 readable bytes after the last row.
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

        # ---- zero rows[] (H+8 rows) and variant 0 of both tables ----
        vpxor   ymm0, ymm0, ymm0
        mov     rdi, [rbp + G_ROWS]
        lea     rcx, [r10 + 8]
        shl     rcx, 6
        add     rcx, rdi
1:      vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      1b
        mov     rdi, [rbp + G_BT]
        lea     rcx, [rdi + TBLSZ]
2:      vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      2b
        mov     rdi, [rbp + G_DT]
        lea     rcx, [rdi + TBLSZ]
3:      vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      3b

        # ---- scan the input ----
        mov     rsi, [rbp + G_BUF]            # input row pointer
        mov     r12, [rbp + G_XS]
        mov     r13, [rbp + G_YS]
        mov     r15, [rbp + G_ROWS]           # rows[y]
        xor     r14d, r14d                    # n
        vpbroadcastb ymm15, byte ptr [rip + hash_byte]

        xor     ebx, ebx                      # y
.Lrow:
        cmp     rbx, r10
        jge     .Lrows_done
        xor     ecx, ecx                      # xbase
.Lchunk:
        cmp     rcx, [rbp + G_W]
        jge     .Lchunk_done
        vmovdqu  ymm0, [rsi + rcx]            # 32 input bytes
        vpcmpeqb ymm0, ymm0, ymm15            # == '#'
        vpmovmskb eax, ymm0                   # 32 tree bits
        mov     edx, [rbp + G_W]
        sub     edx, ecx                      # W - xbase
        bzhi    eax, eax, edx                 # drop bits past the row end
        mov     rdx, rcx
        shr     rdx, 3
        mov     [r15 + rdx], eax              # rows[y] bits [xbase, xbase+32)
.Lbits:
        test    eax, eax
        jz      .Lnext_chunk
        tzcnt   edx, eax
        add     edx, ecx                      # x
        mov     [r12 + r14*4], edx            # xs[n] = x
        mov     [r13 + r14*4], ebx            # ys[n] = y
        inc     r14
        # RTq: row H-1-x+y, bit p = x+y
        mov     r8, r10
        dec     r8
        sub     r8, rdx
        add     r8, rbx                       # H-1-x+y
        shl     r8, 6
        add     r8, [rbp + G_BT]
        lea     r11d, [edx + ebx]             # p
        mov     edi, r11d
        shr     edi, 3
        and     r11d, 7
        mov     r9d, 1
        shlx    r9d, r9d, r11d
        or      byte ptr [r8 + rdi], r9b
        # RTp: row p = x+y, bit x-y+H-1
        lea     r8d, [edx + ebx]
        shl     r8, 6
        add     r8, [rbp + G_DT]
        lea     r11, [r10 - 1]
        add     r11, rdx
        sub     r11, rbx                      # x-y+H-1
        mov     edi, r11d
        shr     edi, 3
        and     r11d, 7
        mov     r9d, 1
        shlx    r9d, r9d, r11d
        or      byte ptr [r8 + rdi], r9b
        blsr    eax, eax
        jmp     .Lbits
.Lnext_chunk:
        add     rcx, 32
        jmp     .Lchunk
.Lchunk_done:
        add     rsi, [rbp + G_W]
        inc     rsi                           # next input row (W + '\n')
        add     r15, 64
        inc     rbx
        jmp     .Lrow
.Lrows_done:
        mov     [rbp + G_N], r14

        # ---- shifted variants: variant b = variant 0 >> b, b = 1..7 ----
        mov     r8, [rbp + G_W]
        add     r8, r10
        dec     r8                            # rows used: W+H-1
        shl     r8, 6                         # bytes per variant actually used
        mov     rdi, [rbp + G_BT]
        call    .Lshift_table
        mov     rdi, [rbp + G_DT]
        call    .Lshift_table

        vzeroupper
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret

# rdi = table base, r8 = bytes of rows to process.  Clobbers rax, rsi, r11.
# Each row is loaded once; variant b = row >> b is formed with immediate
# shifts (lane j of the result = lane j >> b | lane j+1 << (64-b), and the
# "lane j+1" vector is simply the row loaded 8 bytes further on).
        .macro SHIFTVAR b
        vpsrlq  ymm4, ymm0, \b
        vpsllq  ymm5, ymm1, 64-\b
        vpsrlq  ymm6, ymm2, \b
        vpsllq  ymm7, ymm3, 64-\b
        vpor    ymm4, ymm4, ymm5
        vpor    ymm6, ymm6, ymm7
        vmovdqa [rsi + \b*TBLSZ], ymm4
        vmovdqa [rsi + \b*TBLSZ + 32], ymm6
        .endm
.Lshift_table:
        mov     rsi, rdi
        lea     r11, [rdi + r8]
5:      vmovdqu ymm0, [rsi]
        vmovdqu ymm1, [rsi + 8]
        vmovdqu ymm2, [rsi + 32]
        vmovdqu ymm3, [rsi + 40]
        SHIFTVAR 1
        SHIFTVAR 2
        SHIFTVAR 3
        SHIFTVAR 4
        SHIFTVAR 5
        SHIFTVAR 6
        SHIFTVAR 7
        add     rsi, 64
        cmp     rsi, r11
        jb      5b
        ret
        .size   day03_parse_grid, .-day03_parse_grid

# ---------------------------------------------------------------------------
# Counting rule.  Each square has two diagonals; oriented upward (C above A,
# or same row with C to the right) exactly one of them has cx > ax.  So each
# tree's row stream is ANDed with hm[ax+1] (bits cx > ax) and every square is
# counted exactly once, axis-aligned ones included.
#
# Loop structure.  All trees of one input row share ay, hence the same row[]
# stream, the same shift variants and the same cy range.  They are processed
# K at a time in lock-step (K = 4, 2 or 1), so each cy costs 1 + 2K loads
# instead of 3K.  The loop is bound by 256-bit loads (2 per cycle here).
#
# Register use inside the loops:
#   rbp grid   r15 first tree of the group   r14 n
#   rcx byte offset of row cy (64*(cy-ay))   r10 end offset
#   rdx row[] stream                     B streams: rsi r8 r9 r11
#   [rsp+32+8k] = ax of tree k           D streams: rdi r12 r13 rbx
#   ymm(j*K+k) = X of tree k, row j;  R rows and hm masks in the upper ymms.
# ---------------------------------------------------------------------------

# Hit path for one X register (tree k of the group, row offset j).
        .macro HITROW reg, k, j
        vptest  \reg, \reg
        jz      .Lhr\@
        vmovdqu [rsp], \reg
        popcnt  rax, qword ptr [rsp]
        add     [rbp + G_PART2], rax
        popcnt  rax, qword ptr [rsp + 8]
        add     [rbp + G_PART2], rax
        popcnt  rax, qword ptr [rsp + 16]
        add     [rbp + G_PART2], rax
        popcnt  rax, qword ptr [rsp + 24]
        add     [rbp + G_PART2], rax
        # axis-aligned square iff the hit is at cx = ax + t, t = cy - ay
        mov     rax, rcx
        shr     rax, 6
        add     rax, \j
        add     rax, [rsp + 32 + 8*\k]                   # ax + t
        cmp     rax, 255
        mov     r10d, 255                                # bit 255 is always 0
        cmova   rax, r10
        mov     r10, rax
        shr     r10, 6
        mov     r10, [rsp + r10*8]
        bt      r10, rax
        adc     qword ptr [rbp + G_PART1], 0
        mov     r10, [rsp + 64]                          # restore end offset
.Lhr\@:
        .endm

# Set up tree k of the group: rax -> xs[i], r8 = ay.  Writes its B/D stream
# pointers, saves ax on the stack and loads its hm mask.
        .macro TREE k, breg, dreg, hmreg
        movsxd  r10, dword ptr [rax + 4*\k]
        mov     [rsp + 32 + 8*\k], r10
        shl     r10, 6
        lea     \dreg, [rdi + r10]
        mov     \breg, rsi
        sub     \breg, r10
        shr     r10, 1                                   # ax*32
        add     r10, [rbp + G_HM]
        vmovdqa \hmreg, [r10 + 32]                       # hm[ax+1]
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
        sub     rsp, 72                       # [0,32) spill, [32,64) ax[4], [64] rend

        mov     rbp, rdi
        mov     qword ptr [rbp + G_PART1], 0
        mov     qword ptr [rbp + G_PART2], 0
        mov     r14, [rbp + G_N]
        xor     r15d, r15d                    # i
.Ltree:
        cmp     r15, r14
        jge     .Ltrees_done
        mov     rax, [rbp + G_YS]
        movsxd  r8,  dword ptr [rax + r15*4]  # ay
        # how many consecutive trees share this row?  K = 4, 2 or 1
        lea     r9, [r15 + 3]
        cmp     r9, r14
        jge     1f
        cmp     r8d, dword ptr [rax + r9*4]
        jne     1f
        mov     r11d, 4
        jmp     2f
1:      lea     r9, [r15 + 1]
        cmp     r9, r14
        jge     3f
        cmp     r8d, dword ptr [rax + r9*4]
        jne     3f
        mov     r11d, 2
        jmp     2f
3:      mov     r11d, 1
2:
        # rdx = row[] stream, r10 = end offset
        mov     rdx, r8
        shl     rdx, 6
        add     rdx, [rbp + G_ROWS]
        mov     r10, [rbp + G_H]
        sub     r10, r8
        shl     r10, 6
        mov     [rsp + 64], r10
        # rsi = bt + (ay&7)*TBLSZ + (ay>>3) + (H-1+ay)*64      (minus ax*64 per tree)
        mov     rax, r8
        and     eax, 7
        imul    rax, rax, TBLSZ
        add     rax, [rbp + G_BT]
        mov     r9, r8
        shr     r9, 3
        add     rax, r9
        mov     r9, [rbp + G_H]
        dec     r9
        add     r9, r8
        shl     r9, 6
        lea     rsi, [rax + r9]
        # rdi = dt + (s&7)*TBLSZ + (s>>3) + ay*64, s = H-1-ay   (plus ax*64 per tree)
        mov     r9, [rbp + G_H]
        dec     r9
        sub     r9, r8                        # s
        mov     rax, r9
        and     eax, 7
        imul    rax, rax, TBLSZ
        add     rax, [rbp + G_DT]
        shr     r9, 3
        add     rax, r9
        mov     r9, r8
        shl     r9, 6
        lea     rdi, [rax + r9]
        # per-tree streams (tree 0 last: it reuses rsi/rdi in place)
        mov     rax, [rbp + G_XS]
        lea     rax, [rax + r15*4]
        xor     ecx, ecx                      # start at row cy = ay
        cmp     r11d, 1
        je      .Lk1
        cmp     r11d, 2
        je      .Lk2
        TREE    3, r11, rbx, ymm13
        TREE    2, r9,  r13, ymm12
        TREE    1, r8,  r12, ymm11
        TREE    0, rsi, rdi, ymm10
        mov     r10, [rsp + 64]
        jmp     .Lg4_loop
.Lk2:
        TREE    1, r8,  r12, ymm13
        TREE    0, rsi, rdi, ymm12
        mov     r10, [rsp + 64]
        jmp     .Lg2_loop
.Lk1:
        TREE    0, rsi, rdi, ymm12
        mov     r10, [rsp + 64]
        jmp     .Lg1_loop

# ---- K = 4 trees, 2 rows per iteration; ymm(j*4+k) = tree k, row j ----
.Lg4_loop:
        vmovdqu ymm8, [rdx + rcx + 0]
        vmovdqu ymm0, [rsi + rcx + 0]
        vpand   ymm0, ymm0, [rdi + rcx + 0]
        vpand   ymm0, ymm0, ymm8
        vpand   ymm0, ymm0, ymm10
        vmovdqu ymm1, [r8 + rcx + 0]
        vpand   ymm1, ymm1, [r12 + rcx + 0]
        vpand   ymm1, ymm1, ymm8
        vpand   ymm1, ymm1, ymm11
        vmovdqu ymm2, [r9 + rcx + 0]
        vpand   ymm2, ymm2, [r13 + rcx + 0]
        vpand   ymm2, ymm2, ymm8
        vpand   ymm2, ymm2, ymm12
        vmovdqu ymm3, [r11 + rcx + 0]
        vpand   ymm3, ymm3, [rbx + rcx + 0]
        vpand   ymm3, ymm3, ymm8
        vpand   ymm3, ymm3, ymm13
        vmovdqu ymm9, [rdx + rcx + 64]
        vmovdqu ymm4, [rsi + rcx + 64]
        vpand   ymm4, ymm4, [rdi + rcx + 64]
        vpand   ymm4, ymm4, ymm9
        vpand   ymm4, ymm4, ymm10
        vmovdqu ymm5, [r8 + rcx + 64]
        vpand   ymm5, ymm5, [r12 + rcx + 64]
        vpand   ymm5, ymm5, ymm9
        vpand   ymm5, ymm5, ymm11
        vmovdqu ymm6, [r9 + rcx + 64]
        vpand   ymm6, ymm6, [r13 + rcx + 64]
        vpand   ymm6, ymm6, ymm9
        vpand   ymm6, ymm6, ymm12
        vmovdqu ymm7, [r11 + rcx + 64]
        vpand   ymm7, ymm7, [rbx + rcx + 64]
        vpand   ymm7, ymm7, ymm9
        vpand   ymm7, ymm7, ymm13
        vpor    ymm14, ymm0, ymm1
        vpor    ymm15, ymm2, ymm3
        vpor    ymm14, ymm14, ymm15
        vpor    ymm15, ymm4, ymm5
        vpor    ymm14, ymm14, ymm15
        vpor    ymm15, ymm6, ymm7
        vpor    ymm14, ymm14, ymm15
        vptest  ymm14, ymm14
        jnz     .Lg4_hit
.Lg4_next:
        add     rcx, 128
        cmp     rcx, r10
        jb      .Lg4_loop
        add     r15, 4
        jmp     .Ltree
.Lg4_hit:
        HITROW  ymm0, 0, 0
        HITROW  ymm1, 1, 0
        HITROW  ymm2, 2, 0
        HITROW  ymm3, 3, 0
        HITROW  ymm4, 0, 1
        HITROW  ymm5, 1, 1
        HITROW  ymm6, 2, 1
        HITROW  ymm7, 3, 1
        jmp     .Lg4_next

# ---- K = 2 trees, 4 rows per iteration; ymm(j*2+k) = tree k, row j ----
.Lg2_loop:
        vmovdqu ymm8, [rdx + rcx + 0]
        vmovdqu ymm0, [rsi + rcx + 0]
        vpand   ymm0, ymm0, [rdi + rcx + 0]
        vpand   ymm0, ymm0, ymm8
        vpand   ymm0, ymm0, ymm12
        vmovdqu ymm1, [r8 + rcx + 0]
        vpand   ymm1, ymm1, [r12 + rcx + 0]
        vpand   ymm1, ymm1, ymm8
        vpand   ymm1, ymm1, ymm13
        vmovdqu ymm9, [rdx + rcx + 64]
        vmovdqu ymm2, [rsi + rcx + 64]
        vpand   ymm2, ymm2, [rdi + rcx + 64]
        vpand   ymm2, ymm2, ymm9
        vpand   ymm2, ymm2, ymm12
        vmovdqu ymm3, [r8 + rcx + 64]
        vpand   ymm3, ymm3, [r12 + rcx + 64]
        vpand   ymm3, ymm3, ymm9
        vpand   ymm3, ymm3, ymm13
        vmovdqu ymm10, [rdx + rcx + 128]
        vmovdqu ymm4, [rsi + rcx + 128]
        vpand   ymm4, ymm4, [rdi + rcx + 128]
        vpand   ymm4, ymm4, ymm10
        vpand   ymm4, ymm4, ymm12
        vmovdqu ymm5, [r8 + rcx + 128]
        vpand   ymm5, ymm5, [r12 + rcx + 128]
        vpand   ymm5, ymm5, ymm10
        vpand   ymm5, ymm5, ymm13
        vmovdqu ymm11, [rdx + rcx + 192]
        vmovdqu ymm6, [rsi + rcx + 192]
        vpand   ymm6, ymm6, [rdi + rcx + 192]
        vpand   ymm6, ymm6, ymm11
        vpand   ymm6, ymm6, ymm12
        vmovdqu ymm7, [r8 + rcx + 192]
        vpand   ymm7, ymm7, [r12 + rcx + 192]
        vpand   ymm7, ymm7, ymm11
        vpand   ymm7, ymm7, ymm13
        vpor    ymm14, ymm0, ymm1
        vpor    ymm15, ymm2, ymm3
        vpor    ymm14, ymm14, ymm15
        vpor    ymm15, ymm4, ymm5
        vpor    ymm14, ymm14, ymm15
        vpor    ymm15, ymm6, ymm7
        vpor    ymm14, ymm14, ymm15
        vptest  ymm14, ymm14
        jnz     .Lg2_hit
.Lg2_next:
        add     rcx, 256
        cmp     rcx, r10
        jb      .Lg2_loop
        add     r15, 2
        jmp     .Ltree
.Lg2_hit:
        HITROW  ymm0, 0, 0
        HITROW  ymm1, 1, 0
        HITROW  ymm2, 0, 1
        HITROW  ymm3, 1, 1
        HITROW  ymm4, 0, 2
        HITROW  ymm5, 1, 2
        HITROW  ymm6, 0, 3
        HITROW  ymm7, 1, 3
        jmp     .Lg2_next

# ---- K = 1 trees, 4 rows per iteration; ymm(j*1+k) = tree k, row j ----
.Lg1_loop:
        vmovdqu ymm8, [rdx + rcx + 0]
        vmovdqu ymm0, [rsi + rcx + 0]
        vpand   ymm0, ymm0, [rdi + rcx + 0]
        vpand   ymm0, ymm0, ymm8
        vpand   ymm0, ymm0, ymm12
        vmovdqu ymm9, [rdx + rcx + 64]
        vmovdqu ymm1, [rsi + rcx + 64]
        vpand   ymm1, ymm1, [rdi + rcx + 64]
        vpand   ymm1, ymm1, ymm9
        vpand   ymm1, ymm1, ymm12
        vmovdqu ymm10, [rdx + rcx + 128]
        vmovdqu ymm2, [rsi + rcx + 128]
        vpand   ymm2, ymm2, [rdi + rcx + 128]
        vpand   ymm2, ymm2, ymm10
        vpand   ymm2, ymm2, ymm12
        vmovdqu ymm11, [rdx + rcx + 192]
        vmovdqu ymm3, [rsi + rcx + 192]
        vpand   ymm3, ymm3, [rdi + rcx + 192]
        vpand   ymm3, ymm3, ymm11
        vpand   ymm3, ymm3, ymm12
        vpor    ymm14, ymm0, ymm1
        vpor    ymm15, ymm2, ymm3
        vpor    ymm14, ymm14, ymm15
        vptest  ymm14, ymm14
        jnz     .Lg1_hit
.Lg1_next:
        add     rcx, 256
        cmp     rcx, r10
        jb      .Lg1_loop
        add     r15, 1
        jmp     .Ltree
.Lg1_hit:
        HITROW  ymm0, 0, 0
        HITROW  ymm1, 0, 1
        HITROW  ymm2, 0, 2
        HITROW  ymm3, 0, 3
        jmp     .Lg1_next

.Ltrees_done:
        vzeroupper
        add     rsp, 72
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
