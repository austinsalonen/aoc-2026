# day11.S -- AoC 2026 day 11 "Warehouse Logistics", x86-64 AVX2 + AVX-512, no libc.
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
# whole program is a piecewise map with an astronomical number of pieces (the puzzle
# input collapses runs of over 10^9 consecutive starts onto single values); backward,
# the preimage of {2026} is a set of intervals that stays at a handful for the last
# 120 instructions and grows to 116968 intervals over the first 60.  The two directions
# are cheap at opposite ends, so part 2 meets in the middle:
#
# Backward side, from the last instruction.  The set is kept as sorted, disjoint,
# inclusive integer intervals (lo, hi), two qwords each, holding stored values v and a
# transform T = (s, b), s = +-1, with actual = s*v + b; an unconditional add X changes
# b, an unconditional X - acc flips s and sets b = X - b, and the array is untouched.
# A conditional instruction splits the set S into two parts.  The values that skipped
# it are S itself on the skipped side of Y (A = S n K).  The values that ran it are the
# preimages f^-1(S) on the ran side (B = f^-1(S) n R), where f^-1 o T is another
# transform T' = (s', b'), so B is also a half-line of the array.  Both parts are a
# prefix or a suffix of the array, found by binary search, with the interval straddling
# the boundary clipped.  K and R are complementary half-lines, so A and the image of B
# never interleave: the new array is one part followed by the other, with at most one
# merge where they touch.  A is copied unchanged into the other buffer; B is copied
# through g = T^-1 o T', a translation (vpaddq, two intervals per ymm) or a reflection
# that also reverses the order (vpermq 0x1B, vpsubq from the constant).  The buffers
# then swap.  A set of one interval (most steps on the puzzle input) has a scalar path.
#
# Forward side, from the first instruction.  The line of starting values is cut into
# pieces (a domain interval and a map v -> m*v + c, m = +-1), split where a condition
# changes outcome; unconditional instructions only update a lazy transform G applied
# after every piece.  The pieces are structure-of-arrays, eight per zmm, split with
# mask compares and vpcompressq.
#
# Whichever side is smaller (pieces weighted by FWEIGHT, intervals by BWEIGHT) takes
# the next instruction from its end, until they meet.  On the puzzle input that is
# after 24 instructions, with 236 pieces against 1214 intervals.  The answer is the sum
# over the pieces of |f(D) n S|, the measure of an interval of stored values within the
# set: two searches for C(x) = the measure of S up to x, from a prefix sum of the
# interval lengths.  The searches run eight pieces per zmm: the top levels look up
# register-held tables with vpermi2q, the rest probe the array with vpgatherqq.
#
# Parsing finds the line ends first (vpcmpeqb masks), so lines parse independently,
# and converts up to 15 digits at once with vpshufb / vpmaddubsw / vpmaddwd.  Part 1
# runs each instruction as soon as it is parsed.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]          maplen   qword
#   [8]          n        qword, bytes of text
#   [16]         count    qword, instructions parsed
#   [0x1000]     prog     up to 4096 records of 32 bytes: X, Y, kind byte (0 add,
#                         1 sub), cond byte (0 none, 1 '<', 2 '>')
#   [0x100000]   buf0     8 MiB, intervals (lo, hi); buf1 also holds the line ends
#   [0x900000]   buf1     8 MiB   during the parse
#   [0x1100000]  fbuf0    8 MiB, pieces: lo, hi, m, c arrays 2 MiB apart
#   [0x1900000]  fbuf1    8 MiB
#   [0x2100000]  text     n bytes of input followed by >= 64 zero bytes
#
# Error codes from solve: 1 a malformed line, 2 more intervals or pieces than a buffer
#   holds, 3 more than 4096 instructions.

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
        .set    BUF0,       0x100000
        .set    BUFSZ,      0x800000
        .set    BUF1,       BUF0 + BUFSZ
        .set    CAP,        BUFSZ / 16 - 64
        .set    FBUF0,      BUF1 + BUFSZ
        .set    FBUFSZ,     0x800000
        .set    FBUF1,      FBUF0 + FBUFSZ
        .set    ARR,        FBUFSZ / 4  # the piece fields lo, hi, m, c are arrays this far apart
        .set    FCAP,       ARR / 8 - 16
        .set    TEXT,       FBUF1 + FBUFSZ
        .set    HUGE,       0x4000000000000000   # the forward side's starting domain: [-HUGE, HUGE]
        .set    FWEIGHT,    4           # the forward side moves while FWEIGHT * pieces
        .set    BWEIGHT,    1           #   <= BWEIGHT * intervals
        .set    START,      2026

# solve's stack frame
        .set    S_P1,       0           # &part1
        .set    S_P2,       8           # &part2
        .set    S_BASE,     16          # &prog[0]
        .set    S_OP,       24          # 1 '<', 2 '>'
        .set    S_Y,        32
        .set    S_S2,       40          # s'
        .set    S_B2,       48          # b'
        .set    S_REV,      56          # g reverses the order (kind == sub)
        .set    S_BETA,     64          # g's constant
        .set    S_M,        72          # stored coordinates: the largest value of the low side
        .set    S_KLOW,     80          # A is the low part
        .set    S_ASTART,   88
        .set    S_ACNT,     96
        .set    S_BSTART,   104
        .set    S_BCNT,     112
        .set    S_NLOW,     120
        .set    S_NHIGH,    128
        .set    S_POS,      136
        .set    S_FL,       144
        .set    S_FPTR,     152         # forward side: the next instruction
        .set    S_FCUR,     160         # its piece buffers
        .set    S_FOTH,     168
        .set    S_FN,       176         # pieces
        .set    S_GS,       184         # G = (gs, gb)
        .set    S_GB,       192
        .set    S_SVBX,     208         # backward state while the forward side runs
        .set    S_SVBP,     216
        .set    S_SV12,     224
        .set    S_SV13,     232
        .set    S_SV14,     240
        .set    S_SV15,     248
        .set    S_SVSI,     256
        .set    S_TAB,      264         # 256 bytes: the meeting's top-level tables
        .set    FRAME,      520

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
# Up to 15 digits at once: the digit bytes of the next 16 are a vpcmpub mask, their
# count its trailing ones; vpshufb right-aligns them, and vpmaddubsw / vpmaddwd /
# vpackusdw / vpmaddwd fold them to two 8-digit halves.  Longer numbers take the loop.
1:      vmovdqu xmm0, [r8]
        vpsubb  xmm0, xmm0, xmm16
        vpcmpub k1, xmm0, xmm17, 2              # digit bytes
        kmovw   eax, k1
        not     eax
        tzcnt   eax, eax                        # digits
        jz      .Lerr1
        cmp     eax, 16
        jae     3f
        vpshufb xmm0, xmm0, [r10 + rax]
        add     r8, rax
        vpmaddubsw xmm0, xmm0, xmm18            # 10, 1
        vpmaddwd xmm0, xmm0, xmm19              # 100, 1
        vpackusdw xmm0, xmm0, xmm0
        vpmaddwd xmm0, xmm0, xmm20              # 10000, 1
        vmovq   rax, xmm0
        mov     edx, eax
        shr     rax, 32
        imul    rdx, rdx, 100000000
        lea     \dst, [rax + rdx]
        jmp     4f
3:      movzx   eax, byte ptr [r8]
        sub     eax, '0'
        xor     \dst, \dst
2:      imul    \dst, \dst, 10
        add     \dst, rax
        inc     r8
        movzx   eax, byte ptr [r8]
        sub     eax, '0'
        cmp     eax, 9
        jbe     2b
4:      mov     rax, \dst
        neg     rax
        test    r11d, r11d
        cmovnz  \dst, rax
        .endm

# Part descriptors for a conditional step: source pointer r8, count rcx, reverse flag
# r11d and the constant in ymm15 (every qword), as write_part and first_lo want them.
        .macro  SETUP_A
        mov     r8, [rsp + S_ASTART]
        shl     r8, 4
        add     r8, r13
        mov     rcx, [rsp + S_ACNT]
        xor     r11d, r11d
        vpxor   ymm15, ymm15, ymm15
        .endm

        .macro  SETUP_B
        mov     r8, [rsp + S_BSTART]
        shl     r8, 4
        add     r8, r13
        mov     rcx, [rsp + S_BCNT]
        mov     r11d, [rsp + S_REV]
        vpbroadcastq ymm15, qword ptr [rsp + S_BETA]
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
        mov     r14, rdi                        # h
        mov     [rsp + S_P1], rsi
        mov     [rsp + S_P2], rdx

# ---- parse
# First the line ends: vpcmpeqb against '\n' over 64 bytes at a time, the set bits of
# the mask walked with tzcnt / blsr into an array of dword offsets (in buf1, unused
# until part 2), and the text length appended as the end of a last unterminated line.
# The text is followed by zero bytes, so the last block needs no mask.  The lines are
# then parsed one by one from that array: no line's start depends on how the previous
# one parsed, so the out-of-order core overlaps several of them.
        lea     r15, [r14 + TEXT]
        mov     r9, [r14 + H_N]
        lea     r12, [r14 + BUF1]               # the line ends
        mov     r13, r12
        mov     eax, '\n'
        vpbroadcastb zmm21, eax
        xor     ecx, ecx
.Lnl:
        cmp     rcx, r9
        jae     .Lnl_done
        vpcmpeqb k1, zmm21, [r15 + rcx]
        kmovq   rax, k1
        test    rax, rax
        jz      2f
1:      tzcnt   rdx, rax
        add     edx, ecx
        mov     [r13], edx
        add     r13, 4
        blsr    rax, rax
        jnz     1b
2:      add     rcx, 64
        jmp     .Lnl
.Lnl_done:
        mov     [r13], r9d
        add     r13, 4
        lea     rdi, [r14 + PROG]
        mov     [rsp + S_BASE], rdi
        mov     eax, '0'
        vpbroadcastb xmm16, eax
        mov     eax, 9
        vpbroadcastb xmm17, eax
        vmovdqa64 xmm18, [rip + .Lw10]
        vmovdqa64 xmm19, [rip + .Lw100]
        vmovdqa64 xmm20, [rip + .Lw10000]
        lea     r10, [rip + .Lralign]
        xor     ecx, ecx                        # instructions
        mov     ebx, START                      # part 1's acc
        xor     ebp, ebp                        # the next line's start
.Lparse:
        cmp     r12, r13
        jae     .Lparse_done
        mov     r9d, [r12]                      # this line's end
        add     r12, 4
        lea     r8, [r15 + rbp]
        lea     rbp, [r9 + 1]
        add     r9, r15
        cmp     r8, r9
        je      .Lparse                         # blank line
        cmp     ecx, MAX_PROG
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
        je      .Lp_next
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
        jne     .Lerr1
.Lp_next:
# ---- part 1, as each instruction is parsed: run it on acc (rbx, from 2026)
        mov     rdx, [rdi + P_X]
        movzx   eax, byte ptr [rdi + P_COND]
        test    eax, eax
        jz      .Lfwd_apply
        cmp     eax, 1
        jne     1f
        cmp     rbx, [rdi + P_Y]                # if acc < Y
        jge     .Lfwd_next
        jmp     .Lfwd_apply
1:      cmp     rbx, [rdi + P_Y]                # if acc > Y
        jle     .Lfwd_next
.Lfwd_apply:
        cmp     byte ptr [rdi + P_KIND], 0
        jne     2f
        add     rbx, rdx
        jmp     .Lfwd_next
2:      sub     rdx, rbx
        mov     rbx, rdx
.Lfwd_next:
        add     rdi, P_SIZE
        inc     ecx
        jmp     .Lparse
.Lparse_done:
        mov     [r14 + H_COUNT], rcx
        mov     rax, rbx
.Lfwd_done:
        mov     rdx, [rsp + S_P1]
        mov     [rdx], rax

# ---- part 2: meet in the middle
# The backward interval set (below) grows as it walks towards the start of the program,
# and the forward piece list grows as it walks away from it.  Each side is cheap for
# the stretch of the program the other finds expensive, so both run at once: whichever
# side is currently smaller takes the next instruction from its end, until they meet
# at some instruction j.  Then the answer is the sum, over the forward pieces of the
# first j instructions (a domain interval D and a slope +-1 map f), of the size of
# f(D) n S, where S is the backward set of instructions j.. ; prefix sums of the
# interval lengths make each of those two binary searches.
#
# Backward state:
#   rbx = s, r12 = b         actual = s * stored + b
#   r13 = current buffer, r15 = the other, rbp = intervals in the current buffer
#   rsi = one past the last instruction the backward side has not taken yet
# Forward state, in the frame: S_FPTR the next instruction, S_FCUR / S_FOTH the piece
# buffers, S_FN the piece count, and a lazy transform G = (S_GS, S_GB) applied after
# every piece's own map (unconditional instructions only update G).  A piece is four
# qwords in four arrays ARR bytes apart: lo, hi (its domain, inclusive), m = +-1, c;
# the value after the first instructions is G(m*v + c).  Their order does not matter.
        lea     r13, [r14 + BUF0]
        lea     r15, [r14 + BUF1]
        mov     qword ptr [r13], START
        mov     qword ptr [r13 + 8], START
        mov     ebp, 1
        mov     ebx, 1
        xor     r12d, r12d
        mov     rsi, [r14 + H_COUNT]
        shl     rsi, 5
        add     rsi, [rsp + S_BASE]             # one past the last instruction
        mov     rax, [rsp + S_BASE]
        mov     [rsp + S_FPTR], rax
        lea     rax, [r14 + FBUF0]
        mov     [rsp + S_FCUR], rax
        lea     rcx, [r14 + FBUF1]
        mov     [rsp + S_FOTH], rcx
        movabs  rdx, HUGE
        mov     [rax + ARR], rdx                # one piece: [-HUGE, HUGE], v -> v
        neg     rdx
        mov     [rax], rdx
        mov     qword ptr [rax + 2*ARR], 1
        mov     qword ptr [rax + 3*ARR], 0
        mov     qword ptr [rsp + S_FN], 1
        mov     qword ptr [rsp + S_GS], 1
        mov     qword ptr [rsp + S_GB], 0
        .p2align 5
.Lback:
        cmp     [rsp + S_FPTR], rsi
        jae     .Lback_done                     # the two sides have met
        imul    rax, [rsp + S_FN], FWEIGHT
        imul    rcx, rbp, BWEIGHT
        cmp     rax, rcx
        jbe     .Lfwd_step
        sub     rsi, P_SIZE
        mov     rdx, [rsi + P_X]
        movzx   eax, byte ptr [rsi + P_COND]
        test    eax, eax
        jnz     .Lcond_step
        cmp     byte ptr [rsi + P_KIND], 0
        jne     1f
        sub     r12, rdx                        # T' = (s, b - X)
        jmp     .Lback
1:      neg     rbx                             # T' = (-s, X - b)
        sub     rdx, r12
        mov     r12, rdx
        jmp     .Lback

# ---- one forward instruction
.Lfwd_step:
        mov     rax, [rsp + S_FPTR]
        lea     rcx, [rax + P_SIZE]
        mov     [rsp + S_FPTR], rcx
        mov     rdx, [rax + P_X]
        movzx   ecx, byte ptr [rax + P_COND]
        test    ecx, ecx
        jnz     .Lfcond
        cmp     byte ptr [rax + P_KIND], 0
        jne     1f
        add     [rsp + S_GB], rdx               # G = (gs, gb + X)
        jmp     .Lback
1:      neg     qword ptr [rsp + S_GS]          # G = (-gs, X - gb)
        sub     rdx, [rsp + S_GB]
        mov     [rsp + S_GB], rdx
        jmp     .Lback
.Lfcond:
        mov     r8, [rsp + S_FN]
        lea     r9, [r8 + r8]
        cmp     r9, FCAP
        ja      .Lerr2
        mov     [rsp + S_SVBX], rbx
        mov     [rsp + S_SVBP], rbp
        mov     [rsp + S_SV12], r12
        mov     [rsp + S_SV13], r13
        mov     [rsp + S_SV14], r14
        mov     [rsp + S_SV15], r15
        mov     [rsp + S_SVSI], rsi
# The condition is on w = G(u), u = m*v + c.  In terms of u it is u < Y' or u > Y':
# G = (+1, gb) gives Y' = Y - gb and the same op, G = (-1, gb) gives Y' = gb - Y and the
# other op.  The instruction itself, conjugated by G, maps u to u + d (add, d = gs*X)
# or to e - u (sub, e = gs*(X - 2 gb)), so a piece that runs it gets (m, c + d) or
# (-m, e - c) and G stays as it is.
        mov     r9, [rsp + S_GS]
        mov     r10, [rsp + S_GB]
        mov     r11, [rax + P_Y]
        movzx   esi, byte ptr [rax + P_KIND]
        sub     r11, r10                        # Y - gb
        mov     r12, r11
        neg     r12                             # gb - Y
        mov     r13d, 3
        sub     r13d, ecx                       # the other op
        lea     r14, [r10 + r10]
        mov     rbx, rdx                        # d
        mov     r15, rdx
        sub     r15, r14                        # X - 2 gb
        mov     r14, r15
        neg     r14
        mov     rax, rbx
        neg     rax
        test    r9, r9
        cmovs   r11, r12                        # Y'
        cmovs   ecx, r13d                       # op'
        cmovs   r15, r14                        # e
        cmovs   rbx, rax                        # d
        xor     ebp, ebp
        cmp     ecx, 2
        sete    bpl                             # the ran side is v >= t when m = +1
        vpbroadcastq zmm16, r11                 # Y'
        vpbroadcastq zmm17, rbx                 # d
        vpbroadcastq zmm18, r15                 # e
        vpxorq  zmm19, zmm19, zmm19
        vpternlogq zmm24, zmm24, zmm24, 0xff    # -1
        neg     ebp
        kmovb   k7, ebp                         # rh for m = +1, in every lane
        mov     eax, esi                        # kind
        mov     rsi, [rsp + S_FCUR]
        mov     rdi, [rsp + S_FOTH]
# Eight pieces per step.  Each piece [lo, hi] splits at t = m*(Y' - c) + rh, where
# rh = 1 if the ran side is v >= t (else v < t): the low part [lo, min(hi, t-1)]
# exists if lo < t, the high part [max(lo, t), hi] if t <= hi.  The order of the
# pieces does not matter (neither the next step nor the final sum looks at it), so
# every piece writes the part that holds its lo in place, with aligned stores at its
# own index, and only the pieces that really split (lo < t <= hi) add their high part
# [t, hi] to a second stream after the first FN, compressed in registers with
# vpcompressq.
        .macro  FSPLIT sub
        mov     ecx, 8
        cmp     r8, 8
        cmovb   ecx, r8d
        mov     eax, 0xff
        bzhi    eax, eax, ecx
        kmovb   k1, eax                         # the lanes holding pieces
        vmovdqa64 zmm0, [rsi]                   # lo
        vmovdqa64 zmm1, [rsi + ARR]             # hi
        vmovdqa64 zmm2, [rsi + 2*ARR]           # m
        vmovdqa64 zmm3, [rsi + 3*ARR]           # c
        vpmovq2m k2, zmm2                       # m < 0
        kxorb   k3, k2, k7                      # rh
        vpsubq  zmm4, zmm16, zmm3               # Y' - c
        vpsubq  zmm4{k2}, zmm19, zmm4           # m*(Y' - c)
        vpsubq  zmm4{k3}, zmm4, zmm24           # t
        .if \sub
        vpsubq  zmm5, zmm19, zmm2               # ran: (-m, e - c)
        vpsubq  zmm6, zmm18, zmm3
        .else
        vmovdqa64 zmm5, zmm2                    # ran: (m, c + d)
        vpaddq  zmm6, zmm3, zmm17
        .endif
        vpcmpq  k4, zmm0, zmm4, 1               # lo < t: the first part is the low one
        vpcmpq  k5{k1}, zmm4, zmm1, 2           # t <= hi
        kandb   k5, k5, k4                      # split
        kxorb   k6, k4, k3                      # the first part ran: low and !rh, or high and rh
        vpblendmq zmm7{k6}, zmm2, zmm5          # its m
        vpblendmq zmm8{k6}, zmm3, zmm6          # its c
        vpaddq  zmm9, zmm4, zmm24
        vpminsq zmm9, zmm9, zmm1
        vpblendmq zmm9{k4}, zmm1, zmm9          # its hi: min(hi, t - 1) if low, else hi
        vmovdqa64 [r13]{k1}, zmm0
        vmovdqa64 [r13 + ARR]{k1}, zmm9
        vmovdqa64 [r13 + 2*ARR]{k1}, zmm7
        vmovdqa64 [r13 + 3*ARR]{k1}, zmm8
        add     r13, 64
        kortestb k5, k5
        jz      1f
        vpblendmq zmm10{k3}, zmm2, zmm5         # the high part's m and c: ran if rh
        vpblendmq zmm11{k3}, zmm3, zmm6
        kmovb   eax, k5
        popcnt  eax, eax
        vpcompressq zmm4{k5}{z}, zmm4
        vpcompressq zmm1{k5}{z}, zmm1
        vpcompressq zmm10{k5}{z}, zmm10
        vpcompressq zmm11{k5}{z}, zmm11
        vmovdqu64 [rdi], zmm4
        vmovdqu64 [rdi + ARR], zmm1
        vmovdqu64 [rdi + 2*ARR], zmm10
        vmovdqu64 [rdi + 3*ARR], zmm11
        lea     rdi, [rdi + rax*8]
1:      add     rsi, 64
        sub     r8, 8
        .endm

        mov     r13, rdi                        # first parts: in place
        lea     rdi, [rdi + r8*8]               # split-off parts: after them
        test    eax, eax
        jnz     .Lfsub
        .p2align 5
2:      FSPLIT  0
        jg      2b
        jmp     .Lfcond_done
.Lfsub:
        .p2align 5
2:      FSPLIT  1
        jg      2b
.Lfcond_done:
        mov     rax, [rsp + S_FOTH]
        mov     rcx, [rsp + S_FCUR]
        mov     [rsp + S_FCUR], rax
        mov     [rsp + S_FOTH], rcx
        sub     rdi, rax
        shr     rdi, 3
        mov     [rsp + S_FN], rdi
        mov     rbx, [rsp + S_SVBX]
        mov     rbp, [rsp + S_SVBP]
        mov     r12, [rsp + S_SV12]
        mov     r13, [rsp + S_SV13]
        mov     r14, [rsp + S_SV14]
        mov     r15, [rsp + S_SV15]
        mov     rsi, [rsp + S_SVSI]
        jmp     .Lback

# ---- one backward conditional instruction
.Lcond_step:
        lea     rcx, [rbp + rbp]
        cmp     rcx, CAP
        ja      .Lerr2
        mov     [rsp + S_OP], rax
        mov     rcx, [rsi + P_Y]
        mov     [rsp + S_Y], rcx
# T' = f^-1 o T: add gives (s, b - X), sub gives (-s, X - b).  g = T^-1 o T' maps the
# stored values of B to stored values of the new array: v -> s*s'*v + s*(b' - b).
        mov     r8, rbx
        mov     r9, r12
        sub     r9, rdx
        xor     r11d, r11d
        cmp     byte ptr [rsi + P_KIND], 0
        je      1f
        neg     r8
        mov     r9, rdx
        sub     r9, r12
        mov     r11d, 1
1:      mov     [rsp + S_S2], r8
        mov     [rsp + S_B2], r9
        mov     [rsp + S_REV], r11
        mov     r10, r9
        sub     r10, r12                        # b' - b
        mov     rdx, r10
        neg     rdx
        test    rbx, rbx
        cmovs   r10, rdx                        # beta = s * (b' - b)
        mov     [rsp + S_BETA], r10
# The boundary between the two sides in stored coordinates.  In actual values the low
# side ends at L = Y-1 (op '<', the ran side is low) or Y (op '>', the skipped side is
# low); the low side's largest stored value is L - b when s = +1 and b - (L+1) when
# s = -1 (the actual high side, from L+1 up, is the stored low side).
        lea     r10, [rcx - 1]
        cmp     eax, 2
        cmove   r10, rcx                        # L
        mov     r11, r10
        sub     r11, r12                        # L - b
        mov     rdx, r12
        sub     rdx, r10
        dec     rdx                             # b - L - 1
        test    rbx, rbx
        cmovns  rdx, r11
        mov     [rsp + S_M], rdx                # m
# A = S on the skipped side K.  K is the actual low side iff op is '>'; it is the stored
# low side iff that agrees with s.  A is the elements with lo <= m, or with hi >= m+1.
        xor     r11d, r11d
        cmp     eax, 2
        sete    r11b
        test    rbx, rbx
        jns     2f
        xor     r11d, 1
2:      mov     [rsp + S_KLOW], r11
        cmp     rbp, 1
        je      .Lone
        lea     r9, [rdx + 1]                   # m + 1
        test    r11d, r11d
        jz      3f
        xor     r10d, r10d                      # first lo >= m+1: the count of lo <= m
        call    lower_bound
        mov     qword ptr [rsp + S_ASTART], 0
        mov     [rsp + S_ACNT], rax
        jmp     4f
3:      mov     r10d, 8                         # first hi >= m+1
        call    lower_bound
        mov     [rsp + S_ASTART], rax
        mov     rcx, rbp
        sub     rcx, rax
        mov     [rsp + S_ACNT], rcx
4:
# B = the elements whose preimage T'(v) lies on the ran side R: actual <= Y-1 (op '<')
# or >= Y+1 (op '>').  With cR that bound, T'(v) on R is v <= or >= c = s'*(cR - b');
# "<=" (a prefix of the array) iff op '<' agrees with s'.
        mov     rcx, [rsp + S_Y]
        lea     r9, [rcx - 1]
        lea     rdx, [rcx + 1]
        mov     eax, [rsp + S_OP]
        cmp     eax, 2
        cmove   r9, rdx                         # cR
        sub     r9, [rsp + S_B2]
        mov     rdx, r9
        neg     rdx
        mov     r8, [rsp + S_S2]
        test    r8, r8
        cmovs   r9, rdx                         # c
        xor     r11d, r11d
        cmp     eax, 1
        sete    r11b
        test    r8, r8
        jns     5f
        xor     r11d, 1
5:      test    r11d, r11d
        jz      6f
        inc     r9                              # count of lo <= c
        xor     r10d, r10d
        call    lower_bound
        mov     qword ptr [rsp + S_BSTART], 0
        mov     [rsp + S_BCNT], rax
        jmp     7f
6:      mov     r10d, 8                         # first hi >= c
        call    lower_bound
        mov     [rsp + S_BSTART], rax
        mov     rcx, rbp
        sub     rcx, rax
        mov     [rsp + S_BCNT], rcx
7:
# ---- write the low part into the other buffer, then the high part after it
        mov     rdi, r15
        mov     rax, [rsp + S_ACNT]
        mov     rcx, [rsp + S_BCNT]
        cmp     qword ptr [rsp + S_KLOW], 0
        je      .Lb_low
        mov     [rsp + S_NLOW], rax
        mov     [rsp + S_NHIGH], rcx
        SETUP_A
        call    write_part
        SETUP_B                                 # the high part's first stored lo
        call    first_lo
        jmp     .Ljunction
.Lb_low:
        mov     [rsp + S_NLOW], rcx
        mov     [rsp + S_NHIGH], rax
        SETUP_B
        call    write_part
        SETUP_A
        call    first_lo
.Ljunction:
        mov     rdx, [rsp + S_M]
        lea     r9, [rdx + 1]
        cmp     rax, r9
        cmovl   rax, r9                         # the high part's first lo, clipped to m+1
        mov     r10, [rsp + S_NLOW]             # pos = nlow
        test    r10, r10
        jz      .Lno_low
        lea     r8, [r15 + r10*8]
        lea     r8, [r8 + r10*8 - 16]           # the low part's last interval
        mov     r9, [r8 + 8]
        cmp     r9, rdx
        cmovg   r9, rdx                         # its hi, clipped to m
        mov     [r8 + 8], r9
        cmp     qword ptr [rsp + S_NHIGH], 0
        je      .Lonly_low
        inc     r9
        cmp     r9, rax
        jne     .Lwrite_high
        dec     r10                             # they touch: the high part overwrites it
        mov     rax, [r8]                       # and keeps its lo
        jmp     .Lwrite_high
.Lno_low:
        cmp     qword ptr [rsp + S_NHIGH], 0
        je      .Lonly_low
.Lwrite_high:
        mov     [rsp + S_POS], r10
        mov     [rsp + S_FL], rax
        lea     rdi, [r10*8]
        lea     rdi, [r15 + rdi*2]
        cmp     qword ptr [rsp + S_KLOW], 0
        je      8f
        SETUP_B
        jmp     9f
8:      SETUP_A
9:      call    write_part
        mov     r10, [rsp + S_POS]
        mov     rax, [rsp + S_FL]
        lea     rdx, [r10*8]
        mov     [r15 + rdx*2], rax              # the high part's first lo, clipped or merged
        add     r10, [rsp + S_NHIGH]
        mov     rbp, r10
        jmp     .Lswap
.Lonly_low:
        mov     rbp, [rsp + S_NLOW]
.Lswap:
        xchg    r13, r15
        jmp     .Lback

# ---- a conditional step on a single interval [lo, hi] (most of them, on the puzzle
# input): the two parts are clipped copies of it, at most two intervals out.
#   rdx = m, r11d = A is the low part
.Lone:
        mov     rdi, rdx                        # m
        mov     rcx, [rsp + S_Y]                # c and the side of B, as below
        lea     r9, [rcx - 1]
        lea     rdx, [rcx + 1]
        mov     eax, [rsp + S_OP]
        cmp     eax, 2
        cmove   r9, rdx
        sub     r9, [rsp + S_B2]
        mov     rdx, r9
        neg     rdx
        mov     r8, [rsp + S_S2]
        test    r8, r8
        cmovs   r9, rdx                         # c
        xor     r10d, r10d
        cmp     eax, 1
        sete    r10b
        test    r8, r8
        jns     1f
        xor     r10d, 1                         # B is v <= c (else v >= c)
1:      mov     rax, [r13]                      # lo
        mov     rcx, [r13 + 8]                  # hi
# B, clipped in the old stored coordinates, then mapped by g -> (r8, r9), r10d valid
        test    r10d, r10d
        jz      2f
        cmp     rax, r9
        setle   r10b
        cmp     rcx, r9
        cmovl   r9, rcx
        mov     r8, rax                         # [lo, min(hi, c)]
        jmp     3f
2:      cmp     rcx, r9
        setge   r10b
        mov     r8, r9
        cmp     rax, r9
        cmovg   r8, rax
        mov     r9, rcx                         # [max(lo, c), hi]
3:      mov     rdx, [rsp + S_BETA]
        cmp     qword ptr [rsp + S_REV], 0
        jne     4f
        add     r8, rdx
        add     r9, rdx
        jmp     5f
4:      sub     rdx, r9
        mov     r9, [rsp + S_BETA]
        sub     r9, r8
        mov     r8, rdx                         # (beta - hi, beta - lo)
5:
# A -> (rax, rcx), rdx valid
        lea     rdx, [rdi + 1]
        test    r11d, r11d
        jz      6f
        cmp     rcx, rdi
        cmovg   rcx, rdi                        # [lo, min(hi, m)]
        xor     edx, edx
        cmp     rax, rdi
        setle   dl
        jmp     7f
6:      cmp     rax, rdx
        cmovl   rax, rdx                        # [max(lo, m+1), hi]
        xor     edx, edx
        cmp     rcx, rax
        setge   dl
7:      test    r11d, r11d                      # order: (low, high)
        jnz     8f
        xchg    rax, r8
        xchg    rcx, r9
        xchg    edx, r10d
8:      mov     rdi, r15
        test    edx, edx
        jz      9f
        mov     [rdi], rax
        mov     [rdi + 8], rcx
        add     rdi, 16
9:      test    r10d, r10d
        jz      11f
        cmp     rdi, r15
        je      10f
        inc     rcx
        cmp     rcx, r8
        jne     10f
        mov     [rdi - 8], r9                   # they touch: one interval
        jmp     11f
10:     mov     [rdi], r8
        mov     [rdi + 8], r9
        add     rdi, 16
11:     sub     rdi, r15
        shr     rdi, 4
        mov     rbp, rdi
        xchg    r13, r15
        jmp     .Lback

.Lback_done:
# ---- the meeting.  C(x), the size of the part of the backward set <= x (stored
# coordinates).  Number the intervals from 1, with a sentinel interval 0 written just
# before the array: lo = -2^63, hi = -(2^62 + 2^60).  With
#   P[i] = the total length of intervals 1..i, P[0] = 0
# and i the last interval with lo <= x:  C(x) = min(x - hi[i] + P[i], P[i]).
# lo and hi are read in place (gathers with a doubled index, 16 bytes per interval);
# only P is built, into the spare forward buffer.  The scan runs eight intervals per
# step: two zmm loads, vpermt2q splits them into eight lo and eight hi, and three
# valignq / vpaddq rounds make the running sum in-register.  It may read and write up
# to seven intervals past the end; nothing reads those entries.
        xor     eax, eax
        test    rbp, rbp
        jz      .Lp2_store                      # nothing reaches 2026
        mov     rdx, [rsp + S_FOTH]
        mov     rcx, 0x8000000000000000
        mov     [r13 - 16], rcx                 # the sentinel
        mov     rcx, 0xb000000000000000
        mov     [r13 - 8], rcx
        mov     [rdx], rax                      # P[0]
        vmovdqu64 zmm20, [rip + .Lperm_lo]
        vmovdqu64 zmm21, [rip + .Lperm_hi]
        vpxorq  zmm22, zmm22, zmm22             # the running total, in every lane
        vpxorq  zmm23, zmm23, zmm23
        vpternlogq zmm24, zmm24, zmm24, 0xff    # -1
        mov     eax, 7
        vpbroadcastq zmm25, rax
        mov     r8, r13
        lea     r11, [rdx + 8]
        lea     rcx, [rbp + 7]
        shr     rcx, 3
        .p2align 5
1:      vmovdqu64 zmm0, [r8]                    # lo0 hi0 .. lo3 hi3
        vmovdqu64 zmm1, [r8 + 64]               # lo4 hi4 .. lo7 hi7
        vmovdqa64 zmm2, zmm0
        vpermt2q zmm2, zmm20, zmm1              # lo0 .. lo7
        vpermt2q zmm0, zmm21, zmm1              # hi0 .. hi7
        vpsubq  zmm3, zmm0, zmm2
        vpsubq  zmm3, zmm3, zmm24               # the lengths
        valignq zmm4, zmm3, zmm23, 7            # shifted up one lane
        vpaddq  zmm3, zmm3, zmm4
        valignq zmm4, zmm3, zmm23, 6            # two lanes
        vpaddq  zmm3, zmm3, zmm4
        valignq zmm4, zmm3, zmm23, 4            # four lanes
        vpaddq  zmm3, zmm3, zmm4
        vpaddq  zmm3, zmm3, zmm22               # P
        vpermq  zmm22, zmm25, zmm3              # carry P[last] into every lane
        vmovdqu64 [r11], zmm3
        add     r8, 128
        add     r11, 64
        dec     rcx
        jnz     1b
# The search for i: with N = n+1 entries and 2^K <= n < 2^(K+1), a first probe at
# n+1 - 2^K leaves a window of 2^K entries, then probes at base + 2^j for j = K-1 .. 0.
# Eight pieces at a time, both ends of each.  The top TL = min(K, 4) levels only ever
# probe L at base + t*2^(K-TL), t < 16, for the two possible bases: those 2 x 16 values
# are held in four zmm and looked up with vpermi2q.  The remaining K-TL levels probe
# L with vpgatherqq and keep the probe index under a vpcmpq mask.
        lzcnt   rax, rbp
        mov     ecx, 63
        sub     ecx, eax                        # K
        mov     eax, 1
        shlx    rax, rax, rcx                   # 2^K
        sub     rbp, rax
        inc     rbp                             # the first probe
        lea     r9, [r13 - 16]                  # L[i] = [r9 + 16 i], hi[i] 8 bytes on
        lea     rax, [rbp + rbp]
        vpbroadcastq zmm26, rax                 # (indices are doubled from here on)
        vpbroadcastq zmm27, [r9 + rax*8]        # L at the first probe
        mov     r8d, 4
        cmp     ecx, 4
        cmovb   r8d, ecx                        # TL
        sub     ecx, r8d                        # the gather levels, K - TL
        mov     r11d, ecx
        lea     eax, [rcx + 1]
        vpbroadcastq zmm25, rax                 # shift from table steps to (doubled) entries
        mov     eax, 1
        shlx    rax, rax, rcx
        vpbroadcastq zmm28, rax                 # the first gather step, doubled
        mov     rax, 0x7fffffffffffffff         # tables: never <= x past 2^TL
        vpbroadcastq zmm0, rax
        vmovdqu64 [rsp + S_TAB], zmm0
        vmovdqu64 [rsp + S_TAB + 64], zmm0
        vmovdqu64 [rsp + S_TAB + 128], zmm0
        vmovdqu64 [rsp + S_TAB + 192], zmm0
        mov     r10d, 1
        shlx    r10d, r10d, r8d                 # 2^TL
        xor     edi, edi
        lea     rsi, [r9 + rbp*8]
        lea     rsi, [rsi + rbp*8]              # the first probe's interval
1:      shlx    rdx, rdi, rcx                   # t * 2^(K-TL)
        shl     rdx, 4
        mov     rax, [r9 + rdx]
        mov     [rsp + S_TAB + rdi*8], rax
        mov     rax, [rsi + rdx]
        mov     [rsp + S_TAB + 128 + rdi*8], rax
        inc     edi
        cmp     edi, r10d
        jb      1b
        vmovdqu64 zmm16, [rsp + S_TAB]          # base 0
        vmovdqu64 zmm17, [rsp + S_TAB + 64]
        vmovdqu64 zmm18, [rsp + S_TAB + 128]    # base = the first probe
        vmovdqu64 zmm19, [rsp + S_TAB + 192]
        mov     eax, 8
        vpbroadcastq zmm22, rax
        mov     rsi, r15                        # the other interval buffer: group records
        mov     r15, [rsp + S_FOTH]             # P
# Stored coordinates of the value after the first j instructions:
#   s*(G(m*v + c) - b) = p*v + q,  p = s*gs * m,  q = s*gs * c + s*(gb - b)
        mov     rax, [rsp + S_GB]
        sub     rax, r12
        imul    rax, rbx
        vpbroadcastq zmm30, rax                 # s*(gb - b)
        imul    rbx, [rsp + S_GS]
        vpbroadcastq zmm29, rbx                 # s*gs
        vpxorq  zmm31, zmm31, zmm31             # the answer, per lane
# The ladder runs level by level over all the groups of eight pieces, so that the
# gathers of one level are independent of each other.  Per group, 256 bytes of the
# spent interval buffer hold a - 1, b and the two probe bases.
        mov     r8, [rsp + S_FCUR]
        mov     r10, [rsp + S_FN]
        add     r10, 7
        shr     r10, 3                          # groups
        mov     rdi, rsi                        # the group records
        mov     rcx, r10
        .p2align 5
.Lg_setup:
        vmovdqu64 zmm6, [r8]                    # lo
        vmovdqu64 zmm7, [r8 + ARR]              # hi
        vmovdqu64 zmm8, [r8 + 2*ARR]            # m
        vmovdqu64 zmm9, [r8 + 3*ARR]            # c
        vpmullq zmm8, zmm8, zmm29               # p
        vpmullq zmm9, zmm9, zmm29
        vpaddq  zmm9, zmm9, zmm30               # q
        vpmullq zmm6, zmm6, zmm8
        vpaddq  zmm6, zmm6, zmm9
        vpmullq zmm7, zmm7, zmm8
        vpaddq  zmm7, zmm7, zmm9
        vpmovq2m k2, zmm8                       # p < 0: the ends swap
        vmovdqa64 zmm10, zmm6
        vmovdqa64 zmm6{k2}, zmm7
        vmovdqa64 zmm7{k2}, zmm10               # f(D) = [a, b]
        vpaddq  zmm6, zmm6, zmm24               # a - 1
        vpcmpq  k3, zmm27, zmm6, 2
        vmovdqa64 zmm11{k3}{z}, zmm26           # base for a - 1
        vpcmpq  k4, zmm27, zmm7, 2
        vmovdqa64 zmm12{k4}{z}, zmm26           # base for b
        vpxorq  zmm13, zmm13, zmm13             # t, in table steps
        vpxorq  zmm14, zmm14, zmm14
        vmovdqa64 zmm15, zmm22                  # 8, 4, 2, 1
        vpaddq  zmm0, zmm13, zmm15              # a - 1
        vmovdqa64 zmm1, zmm0
        vpermi2q zmm1, zmm16, zmm17
        vmovdqa64 zmm2, zmm0
        vpermi2q zmm2, zmm18, zmm19
        vmovdqa64 zmm1{k3}, zmm2                # the table of its base
        vpcmpq  k5, zmm1, zmm6, 2
        vmovdqa64 zmm13{k5}, zmm0
        vpaddq  zmm3, zmm14, zmm15              # b
        vmovdqa64 zmm4, zmm3
        vpermi2q zmm4, zmm16, zmm17
        vmovdqa64 zmm5, zmm3
        vpermi2q zmm5, zmm18, zmm19
        vmovdqa64 zmm4{k4}, zmm5
        vpcmpq  k6, zmm4, zmm7, 2
        vmovdqa64 zmm14{k6}, zmm3
        vpsrlq  zmm15, zmm15, 1
        vpaddq  zmm0, zmm13, zmm15              # a - 1
        vmovdqa64 zmm1, zmm0
        vpermi2q zmm1, zmm16, zmm17
        vmovdqa64 zmm2, zmm0
        vpermi2q zmm2, zmm18, zmm19
        vmovdqa64 zmm1{k3}, zmm2                # the table of its base
        vpcmpq  k5, zmm1, zmm6, 2
        vmovdqa64 zmm13{k5}, zmm0
        vpaddq  zmm3, zmm14, zmm15              # b
        vmovdqa64 zmm4, zmm3
        vpermi2q zmm4, zmm16, zmm17
        vmovdqa64 zmm5, zmm3
        vpermi2q zmm5, zmm18, zmm19
        vmovdqa64 zmm4{k4}, zmm5
        vpcmpq  k6, zmm4, zmm7, 2
        vmovdqa64 zmm14{k6}, zmm3
        vpsrlq  zmm15, zmm15, 1
        vpaddq  zmm0, zmm13, zmm15              # a - 1
        vmovdqa64 zmm1, zmm0
        vpermi2q zmm1, zmm16, zmm17
        vmovdqa64 zmm2, zmm0
        vpermi2q zmm2, zmm18, zmm19
        vmovdqa64 zmm1{k3}, zmm2                # the table of its base
        vpcmpq  k5, zmm1, zmm6, 2
        vmovdqa64 zmm13{k5}, zmm0
        vpaddq  zmm3, zmm14, zmm15              # b
        vmovdqa64 zmm4, zmm3
        vpermi2q zmm4, zmm16, zmm17
        vmovdqa64 zmm5, zmm3
        vpermi2q zmm5, zmm18, zmm19
        vmovdqa64 zmm4{k4}, zmm5
        vpcmpq  k6, zmm4, zmm7, 2
        vmovdqa64 zmm14{k6}, zmm3
        vpsrlq  zmm15, zmm15, 1
        vpaddq  zmm0, zmm13, zmm15              # a - 1
        vmovdqa64 zmm1, zmm0
        vpermi2q zmm1, zmm16, zmm17
        vmovdqa64 zmm2, zmm0
        vpermi2q zmm2, zmm18, zmm19
        vmovdqa64 zmm1{k3}, zmm2                # the table of its base
        vpcmpq  k5, zmm1, zmm6, 2
        vmovdqa64 zmm13{k5}, zmm0
        vpaddq  zmm3, zmm14, zmm15              # b
        vmovdqa64 zmm4, zmm3
        vpermi2q zmm4, zmm16, zmm17
        vmovdqa64 zmm5, zmm3
        vpermi2q zmm5, zmm18, zmm19
        vmovdqa64 zmm4{k4}, zmm5
        vpcmpq  k6, zmm4, zmm7, 2
        vmovdqa64 zmm14{k6}, zmm3
        vpsrlq  zmm15, zmm15, 1
        vpsllvq zmm13, zmm13, zmm25
        vpaddq  zmm11, zmm11, zmm13
        vpsllvq zmm14, zmm14, zmm25
        vpaddq  zmm12, zmm12, zmm14
        vmovdqa64 [rdi], zmm6
        vmovdqa64 [rdi + 64], zmm7
        vmovdqa64 [rdi + 128], zmm11
        vmovdqa64 [rdi + 192], zmm12
        add     r8, 64
        add     rdi, 256
        dec     rcx
        jnz     .Lg_setup
        test    r11d, r11d
        jz      .Lg_levels_done
        .p2align 5
.Lg_level:
        mov     rdi, rsi
        mov     rcx, r10
1:      vmovdqa64 zmm11, [rdi + 128]
        vmovdqa64 zmm12, [rdi + 192]
        vpaddq  zmm14, zmm11, zmm28
        kxnorb  k5, k5, k5
        vpgatherqq zmm18{k5}, [r9 + zmm14*8]
        vpaddq  zmm15, zmm12, zmm28
        kxnorb  k6, k6, k6
        vpgatherqq zmm19{k6}, [r9 + zmm15*8]
        vpcmpq  k3, zmm18, [rdi], 2             # L <= a - 1
        vpcmpq  k4, zmm19, [rdi + 64], 2        # L <= b
        vmovdqa64 [rdi + 128]{k3}, zmm14
        vmovdqa64 [rdi + 192]{k4}, zmm15
        add     rdi, 256
        dec     rcx
        jnz     1b
        vpsrlq  zmm28, zmm28, 1
        dec     r11d
        jnz     .Lg_level
.Lg_levels_done:
        mov     rdi, rsi
        mov     r10, [rsp + S_FN]
        .p2align 5
.Lg_sum:
        mov     ecx, 8
        cmp     r10, 8
        cmovb   ecx, r10d
        mov     eax, 0xff
        bzhi    eax, eax, ecx
        kmovb   k1, eax                         # the lanes holding pieces
        vmovdqa64 zmm11, [rdi + 128]
        vmovdqa64 zmm12, [rdi + 192]
        kxnorb  k5, k5, k5                      # C(x) = min(x - hi[i] + P[i], P[i])
        vpgatherqq zmm18{k5}, [r9 + zmm11*8 + 8]
        kxnorb  k6, k6, k6
        vpgatherqq zmm19{k6}, [r15 + zmm11*4]
        vmovdqa64 zmm0, [rdi]
        vpsubq  zmm18, zmm0, zmm18
        vpaddq  zmm18, zmm18, zmm19
        vpminsq zmm18, zmm18, zmm19             # C(a - 1)
        kxnorb  k5, k5, k5
        vpgatherqq zmm20{k5}, [r9 + zmm12*8 + 8]
        kxnorb  k6, k6, k6
        vpgatherqq zmm21{k6}, [r15 + zmm12*4]
        vmovdqa64 zmm0, [rdi + 64]
        vpsubq  zmm20, zmm0, zmm20
        vpaddq  zmm20, zmm20, zmm21
        vpminsq zmm20, zmm20, zmm21             # C(b)
        vpsubq  zmm20, zmm20, zmm18
        vpaddq  zmm31{k1}, zmm31, zmm20
        add     rdi, 256
        sub     r10, 8
        jg      .Lg_sum
        vextracti64x4 ymm0, zmm31, 1
        vpaddq  ymm0, ymm0, ymm31
        vextracti128 xmm1, ymm0, 1
        vpaddq  xmm0, xmm0, xmm1
        vpshufd xmm1, xmm0, 0x4e
        vpaddq  xmm0, xmm0, xmm1
        vmovq   rax, xmm0
.Lp2_store:
        mov     rdx, [rsp + S_P2]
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
        .size   day11_solve, .-day11_solve


# size_t lower_bound: the first index i in the current array (r13, rbp intervals) with
# field[i] >= r9, where r10 is the field's offset (0 lo, 8 hi); rbp if none.
# Clobbers rcx, rdx, r11.
lower_bound:
        xor     eax, eax
        mov     rcx, rbp
1:      cmp     rax, rcx
        jae     2f
        lea     rdx, [rax + rcx]
        shr     rdx, 1
        mov     r11, rdx
        shl     r11, 4
        add     r11, r10
        cmp     [r13 + r11], r9
        jge     3f
        lea     rax, [rdx + 1]
        jmp     1b
3:      mov     rcx, rdx
        jmp     1b
2:      ret

# write_part: copy rcx intervals from r8 to rdi.  r11d = 0: in order, adding ymm15 to
# every qword.  r11d = 1: reversed, each (lo, hi) becoming (beta - hi, beta - lo).
# Advances rdi.  Clobbers rax, r8, rcx, ymm0.
write_part:
        test    rcx, rcx
        jz      .Lwp_done
        test    r11d, r11d
        jnz     .Lwp_rev
        mov     rax, rcx
        shr     rax, 1
        jz      2f
1:      vmovdqu ymm0, [r8]
        vpaddq  ymm0, ymm0, ymm15
        vmovdqu [rdi], ymm0
        add     r8, 32
        add     rdi, 32
        dec     rax
        jnz     1b
2:      test    ecx, 1
        jz      .Lwp_done
        vmovdqu xmm0, [r8]
        vpaddq  xmm0, xmm0, xmm15
        vmovdqu [rdi], xmm0
        add     rdi, 16
.Lwp_done:
        ret
.Lwp_rev:
        lea     r8, [r8 + rcx*8]
        lea     r8, [r8 + rcx*8 - 16]           # the last interval
        mov     rax, rcx
        shr     rax, 1
        jz      2f
1:      vmovdqu ymm0, [r8 - 16]                 # (loA hiA loB hiB), B the later one
        vpermq  ymm0, ymm0, 0x1b                # (hiB loB hiA loA)
        vpsubq  ymm0, ymm15, ymm0
        vmovdqu [rdi], ymm0
        sub     r8, 32
        add     rdi, 32
        dec     rax
        jnz     1b
2:      test    ecx, 1
        jz      .Lwp_done
        vmovdqu xmm0, [r8]
        vpshufd xmm0, xmm0, 0x4e                # (hi lo)
        vpsubq  xmm0, xmm15, xmm0
        vmovdqu [rdi], xmm0
        add     rdi, 16
        ret

# first_lo: rax = the lo of the first interval the part would write, unclipped.
# Same inputs as write_part (rcx > 0).  Clobbers rdx.
first_lo:
        test    r11d, r11d
        jnz     1f
        mov     rax, [r8]
        vmovq   rdx, xmm15
        add     rax, rdx
        ret
1:      lea     rdx, [r8 + rcx*8]
        mov     rax, [rdx + rcx*8 - 8]          # the last interval's hi
        vmovq   rdx, xmm15
        sub     rdx, rax
        mov     rax, rdx
        ret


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

        .section .rodata
        .p2align 6
.Lw10:      .byte   10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1
.Lw100:     .word   100, 1, 100, 1, 100, 1, 100, 1
.Lw10000:   .word   10000, 1, 10000, 1, 10000, 1, 10000, 1
.Lralign:   .byte   0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80   # digits d -> lanes 16-d..15
            .byte   0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
            .byte   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
.Lperm_lo:  .quad   0, 2, 4, 6, 8, 10, 12, 14
.Lperm_hi:  .quad   1, 3, 5, 7, 9, 11, 13, 15

        .section .note.GNU-stack,"",@progbits
