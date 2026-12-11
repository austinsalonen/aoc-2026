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
# first, compute the set of values the accumulator could have held before it.  The set
# is kept as sorted, disjoint, inclusive integer intervals (lo, hi), two qwords each.
#
# Backwards, an unconditional instruction maps the whole set by one translation or
# reflection.  That is never done to the array: the array holds stored values v and a
# transform T = (s, b), s = +-1, with actual = s*v + b; an unconditional add X changes
# b, an unconditional X - acc flips s and sets b = X - b.  93 of the 184 instructions
# of the puzzle input cost nothing this way.
#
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
# then swap.  The answer is sum(hi - lo + 1) over the final array.
#
# On the puzzle input the set stays below 50 intervals for 150 instructions and grows
# to 116968 at the end; about 720k intervals are copied in all.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]          maplen   qword
#   [8]          n        qword, bytes of text
#   [16]         count    qword, instructions parsed
#   [0x1000]     prog     up to 4096 records of 32 bytes: X, Y, kind byte (0 add,
#                         1 sub), cond byte (0 none, 1 '<', 2 '>')
#   [0x100000]   buf0     8 MiB, intervals (lo, hi)
#   [0x900000]   buf1     8 MiB
#   [0x1100000]  text     n bytes of input followed by >= 64 zero bytes
#
# Error codes from solve: 1 a malformed line, 2 more intervals than a buffer holds,
#   3 more than 4096 instructions.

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
        .set    CAP,        BUFSZ / 16
        .set    TEXT,       BUF1 + BUFSZ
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
        .set    FRAME,      168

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
        lea     r8, [r14 + TEXT]
        mov     r9, [r14 + H_N]
        add     r9, r8                          # end of text
        lea     rdi, [r14 + PROG]
        mov     [rsp + S_BASE], rdi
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
        mov     rsi, [rsp + S_BASE]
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
        mov     rdx, [rsp + S_P1]
        mov     [rdx], rax

# ---- part 2: the preimages of 2026, instruction by instruction, last to first
#   rbx = s, r12 = b         actual = s * stored + b
#   r13 = current buffer, r15 = the other, rbp = intervals in the current buffer
#   rsi = the instruction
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
.Lback:
        sub     rsi, P_SIZE
        cmp     rsi, [rsp + S_BASE]
        jb      .Lback_done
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

.Lback_done:
# ---- part 2 = sum(hi - lo + 1) = (sum of hi) - (sum of lo) + n
        vpxor   ymm0, ymm0, ymm0
        mov     r8, r13
        mov     rcx, rbp
        shr     rcx, 1
        jz      2f
1:      vpaddq  ymm0, ymm0, [r8]
        add     r8, 32
        dec     rcx
        jnz     1b
2:      vextracti128 xmm1, ymm0, 1
        vpaddq  xmm0, xmm0, xmm1
        test    ebp, 1
        jz      3f
        vpaddq  xmm0, xmm0, [r8]
3:      vpextrq rax, xmm0, 1
        vmovq   rdx, xmm0
        sub     rax, rdx
        add     rax, rbp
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

        .section .note.GNU-stack,"",@progbits
