# day11.S -- AoC 2026 day 11 "Warehouse Logistics", x86-64 AVX2, no libc.
#
# Exports the aoc.h contract: day11_load / day11_solve / day11_free.
#
# The input is a program for a one-register machine.  Each line is
#     acc = acc + X        or        acc = X - acc
# optionally followed by "if acc < Y" or "if acc > Y".
# Part 1: run it on acc = 2026.
# Part 2: how many starting values end at 2026.
#
# Every instruction is acc -> acc + X or acc -> X - acc, a translation or a reflection
# of the integer line, run on one side of Y and skipped on the other.  Forward, the
# program is a piecewise map with an astronomical number of pieces (the puzzle input
# collapses runs of over 10^9 consecutive starts onto single values), so part 2 is run
# backwards instead: start with the set {2026} and, for each instruction from last to
# first, compute the set of values the accumulator could have held before it.
#
# Backwards, an unconditional instruction maps the whole set by one translation or
# reflection.  That is never done to the data: values are kept in ENTRY coordinates e
# with a transform T = (sT, bT), sT = +-1, actual = sT*e + bT; an unconditional add X
# changes bT, an unconditional X - acc flips sT and sets bT = X - bT.  93 of the 184
# instructions of the puzzle input cost nothing this way.
#
# A conditional instruction splits the set S into two parts.  The values that skipped
# it are S itself on the skipped side of Y (A = S n K).  The values that ran it are the
# preimages on the ran side (B = f^-1(S) n R = g(S n f(R))), where g = T^-1 o f^-1 o T
# is a translation or a reflection of the entry line.  K and R are complementary
# half-lines, so A and B never interleave: the new S is one after the other.
#
# The set is a "block rope".  A BLOCK is an immutable array of 24-byte records (lo, hi,
# pre): disjoint inclusive intervals sorted by lo, pre = the number of values in the
# records before this one, plus a sentinel record whose pre is the block's total.  An
# ENTRY is a view onto records first..first+niv-1 of a block with its own affine tag:
# entry coordinate e = s*v + b for block values v (s = -1 reverses the order), and the
# count of values it covers, which no transform changes.  S is an array of entries in
# ascending e order; the two parts of a conditional are prefixes/suffixes of it, found
# by binary search over the entries' extreme values and then over the records of the
# one entry that straddles the boundary.  Entries on one side are copied (32 bytes
# each, with g composed into the tag for B), the straddling entry becomes up to two
# narrowed entries over the same block plus two CLIP pieces, new one-record blocks.
# Nothing else is ever copied: the doubling of the set in the last 40 conditionals
# costs a few thousand entry copies instead of 720k interval copies.
#
# Touching intervals are not merged at the junction of A and B.  Instead, when the
# entries are fragmented (more than FLAT_MIN entries averaging fewer than 16 records),
# S is FLATTENED: every interval is written out in order into one new block, touching
# ones merged, and S becomes one entry.  The puzzle input keeps a single interval for
# its first 60 conditionals, doubling it onto itself; the flatten (of a few entries of
# one record each) collapses that every few steps.  Blocks live in two bump-allocated
# arenas; a flatten writes into the arena not in use and abandons the other.
#
# The answer is the sum of the entries' counts.  On the puzzle input: 23 flattens of
# 515 records in all, at most 1056 entries, 3925 entries written, 176 clips.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]          maplen   qword
#   [8]          n        qword, bytes of text
#   [16]         count    qword, instructions parsed
#   [0x1000]     prog     up to 4096 records of 32 bytes: X, Y, kind byte (0 add,
#                         1 sub), cond byte (0 none, 1 '<', 2 '>')
#   [0x100000]   ebuf0    2 MiB, 65536 entries of 32 bytes
#   [0x300000]   ebuf1    2 MiB
#   [0x500000]   arena0   6 MiB of blocks
#   [0xB00000]   arena1   6 MiB
#   [0x1100000]  text     n bytes of input followed by >= 64 zero bytes
#
# Error codes from solve: 1 a malformed line, 2 more entries or blocks than the
#   buffers hold, 3 more than 4096 instructions.

        .set    H_MAPLEN,   0
        .set    H_N,        8
        .set    H_COUNT,    16
        .set    PROG,       0x1000
        .set    MAX_PROG,   4096
        .set    P_X,        0
        .set    P_Y,        8
        .set    P_KIND,     16
        .set    P_COND,     17
        .set    P_SIZE,     32
        .set    EBUF0,      0x100000
        .set    EBUFSZ,     0x200000
        .set    EBUF1,      EBUF0 + EBUFSZ
        .set    ARENA0,     EBUF1 + EBUFSZ
        .set    ARENA_SZ,   0x600000
        .set    ARENA1,     ARENA0 + ARENA_SZ
        .set    TEXT,       ARENA1 + ARENA_SZ
        .set    START,      2026

# entry record
        .set    E_BLK,      0           # qword, &rec[0] of the block
        .set    E_NIV,      8           # dword, records in the view
        .set    E_FIRST,    12          # dword, first record
        .set    E_B,        16          # qword, e = s*v + b
        .set    E_CNT,      24          # qword, values covered; bit 63 set when s = -1
        .set    E_SIZE,     32
        .set    CAP,        EBUFSZ / E_SIZE
# block record
        .set    R_LO,       0
        .set    R_HI,       8
        .set    R_PRE,      16
        .set    R_SIZE,     24
        .set    CLIP_SIZE,  2 * R_SIZE  # a one-record block with its sentinel
# flatten when entries > FLAT_MIN and records < entries << FLAT_SHIFT
        .set    FLAT_MIN,   4
        .set    FLAT_SHIFT, 4

# solve's stack frame (rbp points at it)
        .set    S_P1,       0           # &part1
        .set    S_P2,       8           # &part2
        .set    S_BASE,     16          # &prog[0]
        .set    S_E,        24          # entries in the current array
        .set    S_IVS,      32          # records they reference, in all (mod 2^32)
        .set    S_ARENA,    40          # bump pointer of the current arena
        .set    S_ARENA_B,  48          # base of the current arena
        .set    S_OP,       56          # 1 '<', 2 '>'
        .set    S_X,        64
        .set    S_Y,        72
        .set    S_MA,       80          # A's boundary in entry coordinates
        .set    S_KHA,      88          # A keeps the high side
        .set    S_MB,       96
        .set    S_KHB,      104
        .set    S_REVB,     112         # g reverses the order (kind == sub)
        .set    S_IVSACC,   120         # records referenced by the entries written so far
        .set    S_CUR,      128         # the write cursor after the part being emitted
        .set    S_KH,       136         # emit: keep the high side
        .set    S_REV,      144         # emit: write in reverse order
        .set    S_RUNSRC,   152         # emit: the run of whole entries
        .set    S_RUNLEN,   160
        .set    S_PIECES,   168         # emit: the pieces of the straddling entry
        .set    S_NPIECES,  176
        .set    S_RUNFIRST, 184         # emit: the run comes before the pieces
        .set    S_I,        192         # plan: entries [0, i) are on the low side
        .set    S_STRAD,    200         # plan: entry i straddles the boundary
        .set    S_NLOW,     208         # plan: its pieces on the low side (0..2)
        .set    S_NHIGH,    216
        .set    S_M,        224         # plan: the boundary
        .set    S_MASK,     232         # plan: -1 when the straddling entry has s = -1
        .set    S_B,        240         # plan: its b
        .set    S_FIRST,    248         # plan: its first record
        .set    S_NIV,      256         # plan: its record count
        .set    S_J,        264         # plan: the first record reaching the high side
        .set    S_CLIP,     272         # plan: record j straddles and is clipped
        .set    S_FSTART,   280         # flatten: the new block
        .set    S_FN,       288         # flatten: records written
        .set    S_SAVE_RBX, 296
        .set    S_SAVE_R12, 304
        .set    S_HFIRST,   312         # plan: the e-high view of the straddling entry
        .set    S_HNIV,     320
        .set    S_EHI,      328         # plan: the clipped record's largest e
        .set    S_MV,       352         # 32 bytes: g's negation mask for the b lane
        .set    S_BV,       384         # 32 bytes: g's b and the s flag to add
        .set    S_PLOW,     416         # 2 entry records
        .set    S_PHIGH,    480         # 2 entry records
        .set    FRAME,      544

        .intel_syntax noprefix
        .text

        .globl  day11_load
        .type   day11_load, @function
# void *day11_load(const char *path)
day11_load:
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

        lea     r14, [r12 + TEXT + 64 + 4095]   # header + buffers + text + slack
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
        .size   day11_load, .-day11_load


# Parsing helpers.  r8 is the cursor; the text is followed by zero bytes, so the digit
# loop stops there by itself and a short line fails its literal checks.
        .macro  EXPECT4 val                     # four literal bytes at the cursor
        cmp     dword ptr [r8], \val
        jne     .Lerr1
        add     r8, 4
        .endm

        .macro  EXPECT2 val
        cmp     word ptr [r8], \val
        jne     .Lerr1
        add     r8, 2
        .endm

        .macro  SIGNED dst                      # optional '-', then at least one digit
        xor     r11d, r11d
        cmp     byte ptr [r8], '-'
        jne     1f
        inc     r11d
        inc     r8
1:      movzx   eax, byte ptr [r8]
        sub     eax, '0'
        cmp     eax, 9
        ja      .Lerr1
        xor     \dst, \dst
2:      imul    \dst, \dst, 10
        add     \dst, rax
        inc     r8
        movzx   eax, byte ptr [r8]
        sub     eax, '0'
        cmp     eax, 9
        jbe     2b
        mov     rax, \dst
        neg     rax
        test    r11d, r11d
        cmovnz  \dst, rax
        .endm

        .globl  day11_solve
        .type   day11_solve, @function
# int day11_solve(void *h, int64_t *part1, int64_t *part2)
day11_solve:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, FRAME
        mov     rbp, rsp                        # the frame
        mov     r14, rdi                        # h
        mov     [rbp + S_P1], rsi
        mov     [rbp + S_P2], rdx

# ---- parse
        lea     r8, [r14 + TEXT]
        mov     r9, [r14 + H_N]
        add     r9, r8                          # end of text
        lea     rdi, [r14 + PROG]
        mov     [rbp + S_BASE], rdi
        xor     ecx, ecx                        # instructions
.Lparse:
        cmp     r8, r9
        jae     .Lparse_done
        cmp     byte ptr [r8], '\n'
        jne     1f
        inc     r8                              # blank line
        jmp     .Lparse
1:      cmp     ecx, MAX_PROG
        jae     .Lerr3
        EXPECT4 0x20636361                      # "acc "
        EXPECT2 0x203d                          # "= "
        cmp     byte ptr [r8], 'a'
        jne     .Lp_sub
        EXPECT4 0x20636361                      # "acc "
        EXPECT2 0x202b                          # "+ "
        SIGNED  rdx
        mov     byte ptr [rdi + P_KIND], 0
        jmp     .Lp_cond
.Lp_sub:
        SIGNED  rdx
        EXPECT4 0x61202d20                      # " - a"
        EXPECT2 0x6363                          # "cc"
        mov     byte ptr [rdi + P_KIND], 1
.Lp_cond:
        mov     [rdi + P_X], rdx
        mov     byte ptr [rdi + P_COND], 0
        cmp     r8, r9
        jae     .Lp_next
        cmp     byte ptr [r8], '\n'
        je      .Lp_eol
        EXPECT4 0x20666920                      # " if "
        EXPECT4 0x20636361                      # "acc "
        movzx   eax, byte ptr [r8]
        mov     edx, 1
        cmp     eax, '<'
        je      2f
        mov     edx, 2
        cmp     eax, '>'
        jne     .Lerr1
2:      mov     [rdi + P_COND], dl
        inc     r8
        cmp     byte ptr [r8], ' '
        jne     .Lerr1
        inc     r8
        SIGNED  rdx
        mov     [rdi + P_Y], rdx
        cmp     r8, r9
        jae     .Lp_next
        cmp     byte ptr [r8], '\n'
        jne     .Lerr1
.Lp_eol:
        inc     r8
.Lp_next:
        add     rdi, P_SIZE
        inc     ecx
        jmp     .Lparse
.Lparse_done:
        mov     [r14 + H_COUNT], rcx

# ---- part 1: run the program forward on 2026
        mov     rax, START
        mov     rsi, [rbp + S_BASE]
        test    ecx, ecx
        jz      .Lfwd_done
.Lfwd:
        mov     rdx, [rsi + P_X]
        movzx   r8d, byte ptr [rsi + P_COND]
        test    r8d, r8d
        jz      .Lfwd_apply
        mov     r9, [rsi + P_Y]
        cmp     r8d, 1
        jne     1f
        cmp     rax, r9                         # if acc < Y
        jge     .Lfwd_next
        jmp     .Lfwd_apply
1:      cmp     rax, r9                         # if acc > Y
        jle     .Lfwd_next
.Lfwd_apply:
        cmp     byte ptr [rsi + P_KIND], 0
        jne     2f
        add     rax, rdx
        jmp     .Lfwd_next
2:      sub     rdx, rax
        mov     rax, rdx
.Lfwd_next:
        add     rsi, P_SIZE
        dec     ecx
        jnz     .Lfwd
.Lfwd_done:
        mov     rdx, [rbp + S_P1]
        mov     [rdx], rax

# One part of a conditional: plan the split at its boundary, then write the kept side
# at the cursor rdi.  A is copied unchanged; B is mapped through g (S_MV / S_BV) and
# reversed when g is a reflection.
        .macro  EMIT_A
        mov     rdx, [rbp + S_MA]
        call    plan
        vpxor   ymm14, ymm14, ymm14
        vpxor   ymm15, ymm15, ymm15
        mov     rax, [rbp + S_KHA]
        mov     [rbp + S_KH], rax
        mov     qword ptr [rbp + S_REV], 0
        call    emit
        .endm

        .macro  EMIT_B
        mov     rdx, [rbp + S_MB]
        call    plan
        vmovdqu ymm14, [rbp + S_MV]
        vmovdqu ymm15, [rbp + S_BV]
        mov     rax, [rbp + S_KHB]
        mov     [rbp + S_KH], rax
        mov     rax, [rbp + S_REVB]
        mov     [rbp + S_REV], rax
        call    emit
        .endm

# ---- part 2: the preimages of 2026, instruction by instruction, last to first
#   rbx = sT, r12 = bT         actual = sT * e + bT
#   r13 = current entry array, r15 = the other; the count is in S_E
#   rsi = the instruction, rbp = the frame
        lea     r13, [r14 + EBUF0]
        lea     r15, [r14 + EBUF1]
        lea     rax, [r14 + ARENA0]             # the first block: {2026}
        mov     [rbp + S_ARENA_B], rax
        mov     qword ptr [rax + R_LO], START
        mov     qword ptr [rax + R_HI], START
        mov     qword ptr [rax + R_PRE], 0
        mov     qword ptr [rax + R_SIZE + R_PRE], 1
        lea     rcx, [rax + CLIP_SIZE]
        mov     [rbp + S_ARENA], rcx
        mov     [r13 + E_BLK], rax
        mov     qword ptr [r13 + E_NIV], 1      # niv = 1, first = 0
        mov     qword ptr [r13 + E_B], 0
        mov     qword ptr [r13 + E_CNT], 1
        mov     qword ptr [rbp + S_E], 1
        mov     qword ptr [rbp + S_IVS], 1
        mov     ebx, 1
        xor     r12d, r12d
        mov     rsi, [r14 + H_COUNT]
        shl     rsi, 5
        add     rsi, [rbp + S_BASE]             # one past the last instruction
.Lback:
        sub     rsi, P_SIZE
        cmp     rsi, [rbp + S_BASE]
        jb      .Lback_done
        mov     rdx, [rsi + P_X]
        movzx   eax, byte ptr [rsi + P_COND]
        test    eax, eax
        jnz     .Lcond_step
        cmp     byte ptr [rsi + P_KIND], 0
        jne     1f
        sub     r12, rdx                        # T' = (sT, bT - X)
        jmp     .Lback
1:      neg     rbx                             # T' = (-sT, X - bT)
        sub     rdx, r12
        mov     r12, rdx
        jmp     .Lback

.Lcond_step:
        mov     [rbp + S_OP], rax
        mov     [rbp + S_X], rdx
        mov     rcx, [rsi + P_Y]
        mov     [rbp + S_Y], rcx
# Room: each part is at most E + 1 entries and allocates at most two clip blocks.
        mov     rcx, [rbp + S_E]
        lea     rcx, [rcx + rcx + 2]
        cmp     rcx, CAP
        ja      .Lerr2
        mov     rax, [rbp + S_ARENA]
        add     rax, 4 * CLIP_SIZE
        mov     rcx, [rbp + S_ARENA_B]
        add     rcx, ARENA_SZ
        cmp     rax, rcx
        ja      .Lerr2
# Flatten first when the entries have become fragmented.
        mov     rcx, [rbp + S_E]
        cmp     rcx, FLAT_MIN
        jbe     .Lno_flatten
        mov     rax, [rbp + S_IVS]
        shl     rcx, FLAT_SHIFT
        cmp     rax, rcx
        jae     .Lno_flatten
        call    flatten
        test    eax, eax
        jnz     .Lerr2
.Lno_flatten:
# The boundaries in entry coordinates.  A = S n K: K is actual <= Y ('>') or actual
# >= Y ('<'), i.e. the high side of Y - 1.
        mov     rcx, [rbp + S_Y]
        mov     eax, [rbp + S_OP]
        lea     rdx, [rcx - 1]
        cmp     eax, 2
        cmove   rdx, rcx                        # Ya
        xor     r8d, r8d
        cmp     eax, 1
        sete    r8b                             # keep the actual-high side iff '<'
        call    to_entry
        mov     [rbp + S_MA], rdx
        mov     [rbp + S_KHA], r8
# B' = S n f(R).  add: f(R) is actual <= Y-1+X ('<') or >= Y+1+X ('>');
# sub: f(R) is actual >= X-Y+1 ('<') or <= X-Y-1 ('>').
        mov     rcx, [rbp + S_Y]
        mov     rdx, [rbp + S_X]
        mov     eax, [rbp + S_OP]
        xor     r8d, r8d
        cmp     byte ptr [rsi + P_KIND], 0
        jne     .Lb_sub
        add     rdx, rcx                        # X + Y
        lea     rcx, [rdx - 1]
        cmp     eax, 1
        cmove   rdx, rcx                        # '<': Y - 1 + X, keep low
        cmp     eax, 2
        sete    r8b                             # '>': Y + X, keep high
        jmp     .Lb_m
.Lb_sub:
        sub     rdx, rcx                        # X - Y
        lea     rcx, [rdx - 1]
        cmp     eax, 2
        cmove   rdx, rcx                        # '>': X - Y - 1, keep low
        cmp     eax, 1
        sete    r8b                             # '<': X - Y, keep high
.Lb_m:
        call    to_entry
        mov     [rbp + S_MB], rdx
        mov     [rbp + S_KHB], r8
# g = T^-1 o f^-1 o T on entry coordinates: add X gives e -> e - sT*X, X - acc gives
# e -> sT*(X - 2*bT) - e.  Applied to an entry record as ((rec ^ MV) - MV) + BV with
# MV = (0, 0, mask, 0) and BV = (0, 0, bg, flag): b -> sg*b + bg and the s flag toggles.
        mov     rdx, [rbp + S_X]
        xor     r9d, r9d                        # mask
        xor     r10d, r10d                      # flag
        cmp     byte ptr [rsi + P_KIND], 0
        jne     1f
        mov     rax, rdx
        neg     rax                             # -X
        test    rbx, rbx
        cmovs   rax, rdx                        # bg = -sT*X
        jmp     2f
1:      mov     rax, rdx
        sub     rax, r12
        sub     rax, r12                        # X - 2*bT
        mov     rcx, rax
        neg     rcx
        test    rbx, rbx
        cmovs   rax, rcx                        # bg = sT*(X - 2*bT)
        mov     r9, -1
        movabs  r10, 1 << 63
2:      vpxor   xmm0, xmm0, xmm0
        vmovdqu [rbp + S_MV], ymm0
        vmovdqu [rbp + S_BV], ymm0
        mov     [rbp + S_MV + 16], r9
        mov     [rbp + S_BV + 16], rax
        mov     [rbp + S_BV + 24], r10
        mov     [rbp + S_REVB], r9
# A is the entry-low part iff K is the actual-low side ('>') xor sT < 0.
        xor     ecx, ecx
        cmp     dword ptr [rbp + S_OP], 2
        sete    cl
        test    rbx, rbx
        jns     3f
        xor     ecx, 1
3:      mov     rdi, r15                        # the write cursor
        mov     qword ptr [rbp + S_IVSACC], 0
        test    ecx, ecx
        jz      .Lb_first
        EMIT_A
        EMIT_B
        jmp     .Lstep_done
.Lb_first:
        EMIT_B
        EMIT_A
.Lstep_done:
        mov     rax, rdi
        sub     rax, r15
        shr     rax, 5
        mov     [rbp + S_E], rax
        mov     rax, [rbp + S_IVSACC]
        mov     [rbp + S_IVS], rax
        xchg    r13, r15
        jmp     .Lback

.Lback_done:
# ---- part 2 = the sum of the entries' counts (bit 63 carries the s flags' parity)
        xor     eax, eax
        mov     rcx, [rbp + S_E]
        mov     r8, r13
        test    rcx, rcx
        jz      2f
1:      add     rax, [r8 + E_CNT]
        add     r8, E_SIZE
        dec     rcx
        jnz     1b
2:      btr     rax, 63
        mov     rdx, [rbp + S_P2]
        mov     [rdx], rax

        vzeroupper
        xor     eax, eax
.Lsolve_ret:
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


# to_entry: the actual half-line boundary rdx = Ya (low side = actual <= Ya) and the
# side to keep r8d (1 = high) in entry coordinates.  actual = bT - e <= Ya is
# e >= bT - Ya, the entry-high side of bT - Ya - 1.  Clobbers rax, rcx.
to_entry:
        mov     rax, rdx
        sub     rax, r12                        # Ya - bT
        mov     rcx, r12
        sub     rcx, rdx
        dec     rcx                             # bT - Ya - 1
        test    rbx, rbx
        js      1f
        mov     rdx, rax
        ret
1:      mov     rdx, rcx
        xor     r8d, 1
        ret


# entry_emax: rax = the largest entry coordinate of the entry at r8: rec[last].hi + b
# when s > 0, b - rec[first].lo when s < 0.  Clobbers r10, r11.
entry_emax:
        mov     rax, [r8 + E_CNT]
        sar     rax, 63                         # -1 when s < 0
        mov     r11d, [r8 + E_FIRST]
        mov     r10d, [r8 + E_NIV]
        lea     r10d, [r11 + r10 - 1]           # last
        test    rax, rax
        cmovnz  r10d, r11d                      # s < 0: first
        lea     r11, [rax + 1]
        shl     r11, 3                          # R_HI when s > 0, R_LO when s < 0
        jmp     entry_end

# entry_emin: rax = the smallest entry coordinate: rec[first].lo + b when s > 0,
# b - rec[last].hi when s < 0.  Clobbers r10, r11.
entry_emin:
        mov     rax, [r8 + E_CNT]
        sar     rax, 63
        mov     r11d, [r8 + E_FIRST]
        mov     r10d, [r8 + E_NIV]
        lea     r10d, [r11 + r10 - 1]           # last
        test    rax, rax
        cmovz   r10d, r11d                      # s > 0: first
        mov     r11, rax
        neg     r11
        shl     r11, 3                          # R_LO when s > 0, R_HI when s < 0
entry_end:
        lea     r10, [r10 + r10*2]
        shl     r10, 3
        add     r10, [r8 + E_BLK]
        mov     r10, [r10 + r11]                # the endpoint
        xor     r10, rax
        sub     r10, rax                        # s * endpoint
        add     r10, [r8 + E_B]
        mov     rax, r10
        ret


# plan: split S at the entry coordinate m = rdx: LOW is e <= m, HIGH is e >= m + 1.
# Entries [0, i) are LOW, entries [i + strad, E) are HIGH, and when entry i straddles
# (strad = 1) it is replaced by up to two pieces per side, written to S_PLOW / S_PHIGH
# in ascending e order: a narrowed view of the same block and, when one record crosses
# the boundary, that record clipped into a new one-record block.
# Clobbers rax, rcx, rdx, r8-r11.
plan:
        mov     [rbp + S_M], rdx
        mov     qword ptr [rbp + S_STRAD], 0
        mov     qword ptr [rbp + S_NLOW], 0
        mov     qword ptr [rbp + S_NHIGH], 0
# the first entry whose emax > m: branchless lower bound, base r9 and width rcx
        xor     r9d, r9d
        mov     rcx, [rbp + S_E]
        test    rcx, rcx
        jz      .Lplan_i
1:      cmp     rcx, 1
        jbe     2f
        mov     rax, rcx
        shr     rax, 1
        lea     r8, [r9 + rax]
        shl     r8, 5
        add     r8, r13
        call    entry_emax
        mov     r10, rcx
        shr     r10, 1
        lea     r11, [r9 + r10]
        cmp     rax, rdx
        cmovle  r9, r11                         # emax <= m: it is at mid or after
        sub     rcx, r10
        jmp     1b
2:      mov     r8, r9
        shl     r8, 5
        add     r8, r13
        call    entry_emax
        cmp     rax, rdx
        jg      .Lplan_i
        inc     r9
.Lplan_i:
        mov     [rbp + S_I], r9
        cmp     r9, [rbp + S_E]
        jae     .Lplan_ret
        mov     r8, r9
        shl     r8, 5
        add     r8, r13                         # entry i
        call    entry_emin
        cmp     rax, rdx
        jg      .Lplan_ret                      # entirely HIGH: nothing straddles
        mov     qword ptr [rbp + S_STRAD], 1
        mov     r9, [r8 + E_BLK]
        mov     r10d, [r8 + E_FIRST]
        mov     r11d, [r8 + E_NIV]
        mov     [rbp + S_FIRST], r10
        mov     [rbp + S_NIV], r11
        mov     rcx, [r8 + E_B]
        mov     [rbp + S_B], rcx
        mov     rax, [r8 + E_CNT]
        sar     rax, 63
        mov     [rbp + S_MASK], rax
# Block values v are on the low side iff v <= t - 1: t = m + 1 - b when s > 0 (e = v + b
# <= m), t = b - m when s < 0 (e = b - v <= m is v >= b - m).
        lea     rax, [rdx + 1]
        sub     rax, rcx                        # m + 1 - b
        sub     rcx, rdx                        # b - m
        cmp     qword ptr [rbp + S_MASK], 0
        cmovne  rax, rcx
        mov     rdx, rax                        # t
# the first record j in [first, first + niv) with hi >= t: base r8, width rcx
        mov     r8, r10
        mov     rcx, r11
1:      cmp     rcx, 1
        jbe     2f
        mov     rax, rcx
        shr     rax, 1
        lea     r11, [r8 + rax]
        lea     r11, [r11 + r11*2]
        shl     r11, 3
        cmp     [r9 + r11 + R_HI], rdx
        lea     r11, [r8 + rax]
        cmovl   r8, r11                         # hi < t: j is after mid
        sub     rcx, rax
        jmp     1b
2:      lea     r11, [r8 + r8*2]
        shl     r11, 3
        cmp     [r9 + r11 + R_HI], rdx
        jge     3f
        inc     r8
3:      mov     [rbp + S_J], r8
        lea     r11, [r8 + r8*2]
        shl     r11, 3
        add     r11, r9                         # &rec[j]
        xor     ecx, ecx
        cmp     [r11 + R_LO], rdx
        setl    cl                              # record j crosses the boundary
        mov     [rbp + S_CLIP], rcx
# Pieces.  Records [first, j) are block-low, [j + clip, first + niv) block-high; with
# s > 0 block-low is e-low, with s < 0 it is e-high.  The clipped record's e-interval
# [elo, ehi] splits into [elo, m] (low) and [m + 1, ehi] (high).
        mov     r10d, [rbp + S_FIRST]
        mov     eax, r8d
        sub     eax, r10d                       # niv of the block-low view
        lea     ecx, [r8 + rcx]                 # first of the block-high view
        mov     edx, r10d
        add     edx, [rbp + S_NIV]
        sub     edx, ecx                        # its niv
        cmp     qword ptr [rbp + S_MASK], 0
        je      4f
        xchg    eax, edx                        # s < 0: swap the two views
        xchg    r10d, ecx
4:      # e-low view: first r10d, niv eax; e-high view: first ecx, niv edx
        mov     [rbp + S_HFIRST], rcx
        mov     [rbp + S_HNIV], rdx
        lea     r8, [rbp + S_PLOW]
        test    eax, eax
        jz      5f
        mov     r11d, eax
        call    write_sub
        add     r8, E_SIZE
5:      cmp     qword ptr [rbp + S_CLIP], 0
        je      6f
        # elo of record j = s*lo + b when s > 0, b - hi when s < 0
        mov     rax, [rbp + S_J]
        lea     rax, [rax + rax*2]
        shl     rax, 3
        add     rax, r9                         # &rec[j]
        mov     rcx, [rax + R_LO]
        mov     rdx, [rax + R_HI]
        mov     r10, [rbp + S_MASK]
        test    r10, r10
        jz      7f
        xchg    rcx, rdx                        # s < 0: (-hi, -lo)
7:      xor     rcx, r10
        sub     rcx, r10
        xor     rdx, r10
        sub     rdx, r10
        add     rcx, [rbp + S_B]                # elo
        add     rdx, [rbp + S_B]                # ehi
        mov     [rbp + S_EHI], rdx
        mov     rdx, [rbp + S_M]
        call    write_clip                      # [elo, m] at r8
        add     r8, E_SIZE
        # the high clip [m + 1, ehi] is the first high piece
        mov     rcx, [rbp + S_M]
        inc     rcx
        mov     rdx, [rbp + S_EHI]
        push    r8
        lea     r8, [rbp + S_PHIGH]
        call    write_clip
        pop     r8
        mov     qword ptr [rbp + S_NHIGH], 1
6:      sub     r8, rbp
        sub     r8, S_PLOW
        shr     r8, 5
        mov     [rbp + S_NLOW], r8
        mov     r11d, [rbp + S_HNIV]
        test    r11d, r11d
        jz      .Lplan_ret
        mov     r10d, [rbp + S_HFIRST]
        mov     r8, [rbp + S_NHIGH]
        shl     r8, 5
        lea     r8, [rbp + r8 + S_PHIGH]
        call    write_sub
        inc     qword ptr [rbp + S_NHIGH]
.Lplan_ret:
        ret

# write_sub: the entry record at r8 = records [r10d, r10d + r11d) of block r9 with the
# straddling entry's tag (S_B, S_MASK).  Clobbers rax, rcx, rdx.
write_sub:
        mov     [r8 + E_BLK], r9
        mov     [r8 + E_NIV], r11d
        mov     [r8 + E_FIRST], r10d
        mov     rcx, [rbp + S_B]
        mov     [r8 + E_B], rcx
        lea     ecx, [r10 + r11]
        lea     rcx, [rcx + rcx*2]
        shl     rcx, 3
        mov     rcx, [r9 + rcx + R_PRE]         # pre[first + niv]
        lea     rdx, [r10 + r10*2]
        shl     rdx, 3
        sub     rcx, [r9 + rdx + R_PRE]         # - pre[first]
        mov     rdx, [rbp + S_MASK]
        shl     rdx, 63
        or      rcx, rdx
        mov     [r8 + E_CNT], rcx
        ret

# write_clip: a new one-record block [rcx, rdx] (entry coordinates) from the arena and
# the entry record at r8 viewing it with the identity tag.  Clobbers rax, rdx.
write_clip:
        mov     rax, [rbp + S_ARENA]
        mov     [rax + R_LO], rcx
        mov     [rax + R_HI], rdx
        mov     qword ptr [rax + R_PRE], 0
        sub     rdx, rcx
        inc     rdx                             # the count
        mov     [rax + R_SIZE + R_PRE], rdx
        mov     [r8 + E_BLK], rax
        add     rax, CLIP_SIZE
        mov     [rbp + S_ARENA], rax
        mov     qword ptr [r8 + E_NIV], 1       # niv = 1, first = 0
        mov     qword ptr [r8 + E_B], 0
        mov     [r8 + E_CNT], rdx
        ret


# emit: write the kept side of the plan (S_KH: 1 = HIGH) at the cursor rdi, every record
# mapped through ymm14 / ymm15 (MV, BV), in reverse order when S_REV != 0.  The kept
# side is a run of whole entries and the pieces, pieces last for LOW and first for
# HIGH.  Advances rdi and adds the records referenced to S_IVSACC.
# Clobbers rax, rcx, rdx, r8-r11, ymm0, ymm1, ymm13.
emit:
        mov     r9, [rbp + S_I]
        mov     rcx, [rbp + S_E]
        cmp     qword ptr [rbp + S_KH], 0
        jne     1f
        lea     rax, [rbp + S_PLOW]
        mov     rdx, [rbp + S_NLOW]
        mov     rcx, r9                         # run = [0, i)
        xor     r9d, r9d
        mov     qword ptr [rbp + S_RUNFIRST], 1
        jmp     2f
1:      add     r9, [rbp + S_STRAD]             # run = [i + strad, E)
        sub     rcx, r9
        lea     rax, [rbp + S_PHIGH]
        mov     rdx, [rbp + S_NHIGH]
        mov     qword ptr [rbp + S_RUNFIRST], 0
2:      shl     r9, 5
        add     r9, r13
        mov     [rbp + S_RUNSRC], r9
        mov     [rbp + S_RUNLEN], rcx
        mov     [rbp + S_PIECES], rax
        mov     [rbp + S_NPIECES], rdx
        lea     r8, [rcx + rdx]
        shl     r8, 5
        lea     r11, [rdi + r8]
        mov     [rbp + S_CUR], r11              # the cursor afterwards
        mov     r8d, E_SIZE                     # the stride
        cmp     qword ptr [rbp + S_REV], 0
        je      3f
        lea     rdi, [r11 - E_SIZE]             # reversed: start at the far end
        mov     r8, -E_SIZE
3:      vpxor   xmm13, xmm13, xmm13
        cmp     qword ptr [rbp + S_RUNFIRST], 0
        je      4f
        call    copy_entries
        mov     r9, [rbp + S_PIECES]
        mov     rcx, [rbp + S_NPIECES]
        call    copy_entries
        jmp     5f
4:      mov     r9, [rbp + S_PIECES]
        mov     rcx, [rbp + S_NPIECES]
        call    copy_entries
        mov     r9, [rbp + S_RUNSRC]
        mov     rcx, [rbp + S_RUNLEN]
        call    copy_entries
5:      vpextrd eax, xmm13, 2                   # low dword of qword 1
        add     [rbp + S_IVSACC], rax
        mov     rdi, [rbp + S_CUR]
        ret

# copy_entries: rcx entry records from r9 to rdi, rdi stepping by r8, each mapped as
# ((rec ^ ymm14) - ymm14) + ymm15.  The source records are summed into ymm13: its
# qword 1 then holds the records referenced (mod 2^32) in its low dword.
# Clobbers rax, rcx, r9, r11, ymm0, ymm1.
copy_entries:
        shr     rcx, 1
        jnc     1f
        vmovdqu ymm0, [r9]                      # the odd one
        vpaddq  ymm13, ymm13, ymm0
        vpxor   ymm0, ymm0, ymm14
        vpsubq  ymm0, ymm0, ymm14
        vpaddq  ymm0, ymm0, ymm15
        vmovdqu [rdi], ymm0
        add     r9, E_SIZE
        add     rdi, r8
1:      test    rcx, rcx
        jz      3f
        lea     r11, [r8 + r8]
2:      vmovdqu ymm0, [r9]
        vmovdqu ymm1, [r9 + E_SIZE]
        vpaddq  ymm13, ymm13, ymm0
        vpaddq  ymm13, ymm13, ymm1
        vpxor   ymm0, ymm0, ymm14
        vpxor   ymm1, ymm1, ymm14
        vpsubq  ymm0, ymm0, ymm14
        vpsubq  ymm1, ymm1, ymm14
        vpaddq  ymm0, ymm0, ymm15
        vpaddq  ymm1, ymm1, ymm15
        vmovdqu [rdi], ymm0
        vmovdqu [rdi + r8], ymm1
        add     r9, 2 * E_SIZE
        add     rdi, r11
        dec     rcx
        jnz     2b
3:      ret


# flatten: write every interval of S, in ascending e order and with touching ones
# merged, into one new block in the other arena, and make S the one entry over it.
# T is untouched.  The record being built is at rdi with its hi in r12; rbx is a
# temporary (both are saved and restored).  eax = 0, or 2 when the arena is too small.
# Clobbers rax, rcx, rdx, rdi, r8-r11.
flatten:
        mov     [rbp + S_SAVE_RBX], rbx
        mov     [rbp + S_SAVE_R12], r12
        mov     rdi, ARENA0 + ARENA1
        add     rdi, r14
        sub     rdi, [rbp + S_ARENA_B]
        add     rdi, r14                        # the other arena
        mov     [rbp + S_FSTART], rdi
        mov     qword ptr [rbp + S_FN], 0
        mov     r8, r13
        mov     r9, [rbp + S_E]
.Lfl_entry:
        test    r9, r9
        jz      .Lfl_done
        mov     rax, [r8 + E_BLK]
        mov     ecx, [r8 + E_FIRST]
        lea     rdx, [rcx + rcx*2]
        shl     rdx, 3
        add     rdx, rax                        # &rec[first]
        mov     ecx, [r8 + E_NIV]
        lea     r10, [rcx + 1]
        lea     r10, [r10 + r10*2]
        shl     r10, 3                          # (niv + 1) records at most, sentinel included
        add     r10, rdi
        sub     r10, [rbp + S_FSTART]
        cmp     r10, ARENA_SZ
        ja      .Lfl_full
        mov     r11, [r8 + E_B]
        cmp     qword ptr [r8 + E_CNT], 0
        js      .Lfl_neg
1:      mov     rax, [rdx + R_LO]               # s > 0: ascending, e = v + b
        add     rax, r11
        mov     r10, [rdx + R_HI]
        add     r10, r11
        call    fl_put
        add     rdx, R_SIZE
        dec     ecx
        jnz     1b
        jmp     .Lfl_next
.Lfl_neg:
        lea     rax, [rcx + rcx*2]
        shl     rax, 3
        lea     rdx, [rdx + rax - R_SIZE]       # &rec[last]
1:      mov     rax, r11                        # s < 0: descending, e = b - v
        sub     rax, [rdx + R_HI]
        mov     r10, r11
        sub     r10, [rdx + R_LO]
        call    fl_put
        sub     rdx, R_SIZE
        dec     ecx
        jnz     1b
.Lfl_next:
        add     r8, E_SIZE
        dec     r9
        jmp     .Lfl_entry
.Lfl_done:
        mov     [rdi + R_HI], r12               # close the last record
        mov     rbx, r12
        sub     rbx, [rdi + R_LO]
        inc     rbx
        add     rbx, [rdi + R_PRE]              # the total
        add     rdi, R_SIZE
        mov     [rdi + R_PRE], rbx              # the sentinel
        add     rdi, R_SIZE
        mov     rax, [rbp + S_FSTART]
        mov     [rbp + S_ARENA_B], rax
        mov     [rbp + S_ARENA], rdi
        mov     [r13 + E_BLK], rax
        mov     rcx, [rbp + S_FN]
        mov     [r13 + E_NIV], ecx              # niv = n, first = 0
        mov     dword ptr [r13 + E_FIRST], 0
        mov     qword ptr [r13 + E_B], 0
        mov     [r13 + E_CNT], rbx
        mov     qword ptr [rbp + S_E], 1
        mov     [rbp + S_IVS], rcx
        mov     rbx, [rbp + S_SAVE_RBX]
        mov     r12, [rbp + S_SAVE_R12]
        xor     eax, eax
        ret
.Lfl_full:
        mov     rbx, [rbp + S_SAVE_RBX]
        mov     r12, [rbp + S_SAVE_R12]
        mov     eax, 2
        ret

# fl_put: the next interval [rax, r10]: extend the record being built when it touches,
# otherwise close it and start a new one.  Clobbers rbx.
fl_put:
        cmp     qword ptr [rbp + S_FN], 0
        je      2f
        lea     rbx, [r12 + 1]
        cmp     rax, rbx
        jne     1f
        mov     r12, r10                        # touching: extend
        ret
1:      mov     [rdi + R_HI], r12               # close
        mov     rbx, r12
        sub     rbx, [rdi + R_LO]
        inc     rbx
        add     rbx, [rdi + R_PRE]
        add     rdi, R_SIZE
        mov     [rdi + R_PRE], rbx
        jmp     3f
2:      mov     qword ptr [rdi + R_PRE], 0
3:      mov     [rdi + R_LO], rax
        mov     r12, r10
        inc     qword ptr [rbp + S_FN]
        ret
        .size   day11_solve, .-day11_solve


        .globl  day11_free
        .type   day11_free, @function
# void day11_free(void *h)
day11_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day11_free, .-day11_free

        .section .note.GNU-stack,"",@progbits
