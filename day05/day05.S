# day05.S -- AoC 2026 day 5 "Rhythmic Factory", x86-64 AVX2 + BMI1/BMI2, no libc.
#
# Exports the aoc.h contract: day05_load / day05_solve / day05_free.
#
# The input is one line of microwave buttons:  [A] [*A] [/A] [A->B] [oct] [bksp].
# Part 1: sum of every distinct value reachable from 0 in at most three presses.
# Part 2: sum of every distinct value reachable in any number of presses when the
#         screen holds four digits, i.e. a press whose result exceeds 9999 is a no-op.
#
# Parse: the buttons become a table of records {type, A, B, constants, handler}; [bksp]
#   is [/10].
#   For [/A] the record carries a reciprocal: M = ceil(2^K / A), K = 14 + bits(A), so
#   that x / A == (x * M) >> K exactly for every x < 2^14 (the part 2 values).
# Part 1: with n buttons there are only n + n^2 + n^3 (here 819) press sequences, so
#   it is a scalar depth-3 enumeration with a general 64-bit evaluator (real `div`,
#   digit loops).  Values below 10000 are deduplicated in a 10000-byte visited array,
#   the few larger ones in a small list.
# Part 2: breadth-first closure over the 10000 possible screen values.  A queue of
#   dwords holds the values still to expand; eight are taken at a time into a ymm
#   and every button is applied to all eight lanes with 32-bit vector arithmetic:
#     [A]      x*10 + A           shifts and adds
#     [*A]     x*A                vpmulld
#     [/A]     (x*M) >> K         vpmulld + vpsrld, exact (see above)
#     [oct]    sum of 3-bit fields times 1, 10, 100, 1000; x >= 4096 would need a fifth
#              octal digit, i.e. a result >= 10000, so such lanes are forced invalid
#     [A->B]   x + sum over digit positions i of [digit i == A] * (B - A) * 10^i, with
#              the (B-A)*10^i precomputed per button and "digit i exists" meaning
#              x >= 10^i (or i = 0).  The quotients x/10, x/100, x/1000 come from three
#              independent 16-bit reciprocal multiplies (vpmulhuw: x < 2^14 so the high
#              halves of the dword lanes stay zero) and the digits are q_i - 10*q_{i+1}.
#   Latency matters as much as instruction count here: a block's buttons are
#   independent, but every button's lanes hang off its vector result, and an earlier
#   version with a chain of nine ten-cycle vpmulld's per [A->B] stalled retirement
#   twice per block.  Every dependency chain is kept to about 20 cycles.
#   Results above 9999 are clamped to 10000 and replaced by 0, which is always
#   already visited.  Each lane is then tested-and-set in the byte visited array,
#   giving one "new" bit per lane, 72 per block; the block's new values (about eight
#   of them) are appended to the queue by walking those bits with tzcnt.  The sum is
#   a vector of lane sums over everything taken from the queue.
#
# Handle layout (one anonymous mmap, page aligned, zero filled):
#   [0]      n        qword, bytes of input
#   [8]      maplen   qword
#   [16]     nbtn     dword, set by solve
#   [0x40]    buttons  up to 32 records of 64 bytes
#   [0x1000]  stage    2 x 32 x 32 bytes: a block's clamped candidates per button,
#                      double buffered (see the push below)
#   [0x1800]  masks    2 x 32 bytes: byte k bit i set iff stage lane i of button k is new
#   [0x2000]  vis      10016 bytes, one per screen value, cleared per use
#   [0x5000]  queue    10016 dwords (10000 values + read/write slack)
#   [0xF000]  big      1024 qwords, part 1 values >= 10000
#   [0x11000] text     n bytes of input, followed by >= 64 zero bytes

        .set    H_N,        0
        .set    H_MAPLEN,   8
        .set    H_NBTN,     16
        .set    BT,         0x40
        .set    BT_STRIDE,  64
        .set    BT_SHIFT,   6
        .set    STAGE,      0x1000
        .set    STAGE_SWAP, 0x400               # xor to switch buffers
        .set    MASKS,      0x1800
        .set    VIS,        0x2000
        .set    VIS_BYTES,  10016
        .set    QUEUE,      0x5000
        .set    BIG,        0xF000
        .set    BIG_MAX,    1024
        .set    TEXT,       0x11000
        .set    LIMIT,      10000

        .set    B_TYPE,     0                   # dword: T_*
        .set    B_A,        4                   # dword
        .set    B_B,        8                   # dword
        .set    B_M,        12                  # dword, reciprocal of A (T_DIV)
        .set    B_K,        16                  # dword, shift for M (T_DIV)
        .set    B_D,        16                  # 4 dwords, (B-A)*10^i for i = 0..3 (T_REPL)
        .set    B_H,        32                  # qword, address of the part 2 vector handler
        .set    T_APPEND,   0
        .set    T_MUL,      1
        .set    T_DIV,      2
        .set    T_REPL,     3
        .set    T_OCT,      4

        .intel_syntax noprefix
        .text

        .globl  day05_load
        .type   day05_load, @function
# void *day05_load(const char *path)
day05_load:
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
        .size   day05_load, .-day05_load


        .globl  day05_solve
        .type   day05_solve, @function
# int day05_solve(void *h, int64_t *part1, int64_t *part2)
day05_solve:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        mov     rax, rsp
        sub     rsp, 96
        and     rsp, -32                        # [rsp] scratch; part 1 keeps a pointer at +48
        mov     [rsp + 56], rax                 # saved rsp
        mov     [rsp + 32], rsi                 # part1 out
        mov     [rsp + 40], rdx                 # part2 out
        mov     r15, rdi                        # h

# ---- parse the buttons into records ------------------------------------------
        lea     rsi, [r15 + TEXT]
        mov     r11, rsi
        add     r11, [r15 + H_N]                # end of text
        lea     rdi, [r15 + BT]                 # current record
        xor     ecx, ecx                        # nbtn
.Lp_scan:
        cmp     rsi, r11
        jae     .Lp_done
        movzx   eax, byte ptr [rsi]
        inc     rsi
        cmp     al, '['
        jne     .Lp_scan
        cmp     ecx, 32
        jae     .Lp_done
        movzx   eax, byte ptr [rsi]
        cmp     al, '*'
        je      .Lp_mul
        cmp     al, '/'
        je      .Lp_div
        cmp     al, 'o'
        je      .Lp_oct
        cmp     al, 'b'
        je      .Lp_bksp
        call    .Lnum                           # [A] or [A->B]
        mov     [rdi + B_A], eax
        cmp     byte ptr [rsi], '-'
        jne     .Lp_append
        add     rsi, 2                          # "->"
        call    .Lnum
        mov     [rdi + B_B], eax
        mov     dword ptr [rdi + B_TYPE], T_REPL
        sub     eax, [rdi + B_A]                # B - A, then times 1, 10, 100, 1000
        mov     [rdi + B_D], eax
        imul    eax, eax, 10
        mov     [rdi + B_D + 4], eax
        imul    eax, eax, 10
        mov     [rdi + B_D + 8], eax
        imul    eax, eax, 10
        mov     [rdi + B_D + 12], eax
        jmp     .Lp_next
.Lp_append:
        mov     dword ptr [rdi + B_TYPE], T_APPEND
        jmp     .Lp_next
.Lp_mul:
        inc     rsi
        call    .Lnum
        mov     [rdi + B_A], eax
        mov     dword ptr [rdi + B_TYPE], T_MUL
        jmp     .Lp_next
.Lp_oct:
        mov     dword ptr [rdi + B_TYPE], T_OCT
        jmp     .Lp_next
.Lp_bksp:
        mov     eax, 10                         # [bksp] is [/10]
        jmp     .Lp_div_a
.Lp_div:
        inc     rsi
        call    .Lnum
.Lp_div_a:
        cmp     eax, 1
        adc     eax, 0                          # [/0] would trap: treat as [/1]
        mov     [rdi + B_A], eax
        mov     dword ptr [rdi + B_TYPE], T_DIV
        lzcnt   r8d, eax
        mov     r9d, 46                         # K = 14 + (32 - lzcnt A)
        sub     r9d, r8d
        mov     [rdi + B_K], r9d
        mov     r8d, eax                        # A
        mov     eax, 1
        shlx    rax, rax, r9                    # 2^K
        lea     rax, [rax + r8 - 1]
        xor     edx, edx
        div     r8                              # M = ceil(2^K / A)
        mov     [rdi + B_M], eax
.Lp_next:                                       # skip to the closing ']'
        cmp     rsi, r11
        jae     .Lp_rec
        cmp     byte ptr [rsi], ']'
        lea     rsi, [rsi + 1]
        jne     .Lp_next
.Lp_rec:
        mov     eax, [rdi + B_TYPE]             # part 2 handler for this type
        lea     rdx, [rip + .Lhandlers]
        movsxd  rax, dword ptr [rdx + rax*4]
        add     rax, rdx
        mov     [rdi + B_H], rax
        add     rdi, BT_STRIDE
        inc     ecx
        jmp     .Lp_scan
.Lp_done:
        mov     [r15 + H_NBTN], ecx
        lea     r14, [r15 + BT]
        shl     ecx, BT_SHIFT
        add     r14, rcx                        # end of the button table

# ---- part 1: every sequence of at most three presses ---------------------------
        call    .Lclear_vis
        xor     r12d, r12d                      # part 1 sum
        xor     r13d, r13d                      # entries in big
        xor     edi, edi
        call    .Lins1                          # 0 presses
        lea     rbx, [r15 + BT]                 # first press
.L1_a:
        cmp     rbx, r14
        jae     .L1_done
        xor     edi, edi
        mov     rsi, rbx
        call    .Leval
        mov     rdi, rax
        call    .Lins1
        mov     r8, rdi                         # v1
        lea     r9, [r15 + BT]                  # second press
.L1_b:
        cmp     r9, r14
        jae     .L1_b_done
        mov     rdi, r8
        mov     rsi, r9
        call    .Leval
        mov     rdi, rax
        call    .Lins1
        mov     rbp, rdi                        # v2
        lea     rax, [r15 + BT]                 # third press
        mov     [rsp + 48], rax
.L1_c:
        mov     rsi, [rsp + 48]
        cmp     rsi, r14
        jae     .L1_c_done
        mov     rdi, rbp
        call    .Leval
        mov     rdi, rax
        call    .Lins1
        add     qword ptr [rsp + 48], BT_STRIDE
        jmp     .L1_c
.L1_c_done:
        add     r9, BT_STRIDE
        jmp     .L1_b
.L1_b_done:
        add     rbx, BT_STRIDE
        jmp     .L1_a
.L1_done:
        mov     rax, [rsp + 32]
        mov     [rax], r12

# ---- part 2: closure over the 10000 screen values -----------------------------
        call    .Lclear_vis
        mov     byte ptr [r15 + VIS], 1         # 0 is visited and queued
        mov     dword ptr [r15 + QUEUE], 0
        vpxor   ymm11, ymm11, ymm11
        vmovdqa [r15 + MASKS], ymm11            # nothing staged yet
        vmovdqa [r15 + MASKS + 32], ymm11
        xor     r11d, r11d                      # stage buffer being filled: 0 / STAGE_SWAP
        xor     ebx, ebx                        # queue head
        mov     r12d, 1                         # queue tail
        lea     r13, [r15 + VIS]
        lea     r14, [r15 + QUEUE]
        mov     ebp, [r15 + H_NBTN]
        shl     ebp, BT_SHIFT
        lea     rbp, [r15 + BT + rbp]           # end of the button table
        vpxor   ymm15, ymm15, ymm15             # lane sums
        vmovdqa ymm14, [rip + .Lidx8]           # 0..7
        vmovdqa ymm13, [rip + .Lc10000]
        mov     r8d, [r15 + H_NBTN]
        add     r8d, 7
        shr     r8d, 3                          # mask qwords per block
.L2_block:
        mov     rax, r12
        sub     rax, rbx                        # values left in the queue
        cmp     rax, 8
        jb      .L2_partial                     # rare: only at the start and the end
        vmovdqu ymm12, [r14 + rbx*4]            # x: eight queued values
        add     rbx, 8
.L2_go:
        vpaddd  ymm15, ymm15, ymm12
        lea     rsi, [r15 + BT]
        lea     r9, [r15 + STAGE]
        add     r9, r11                         # this block's stage: 32 bytes per button
        mov     r10, r11
        shr     r10, 5
        lea     r10, [r15 + MASKS + r10]        # this block's masks: a byte per button
.L2_btn:
        jmp     qword ptr [rsi + B_H]
.L2_append:                                     # x*10 + A
        vpslld  ymm0, ymm12, 3
        vpslld  ymm1, ymm12, 1
        vpaddd  ymm0, ymm0, ymm1
        vpbroadcastd ymm1, [rsi + B_A]
        vpaddd  ymm0, ymm0, ymm1
        jmp     .L2_scatter
.L2_mul:                                        # x*A
        vpbroadcastd ymm1, [rsi + B_A]
        vpmulld ymm0, ymm12, ymm1
        jmp     .L2_scatter
.L2_div:                                        # (x*M) >> K == x/A
        vpbroadcastd ymm1, [rsi + B_M]
        vpmulld ymm0, ymm12, ymm1
        vmovd   xmm1, [rsi + B_K]
        vpsrld  ymm0, ymm0, xmm1
        jmp     .L2_scatter
.L2_repl:                                       # replace digit A by B
        vpmulhuw ymm1, ymm12, [rip + .Lc52429]
        vpsrlw  ymm1, ymm1, 3                   # q1 = x / 10
        vpmulhuw ymm2, ymm12, [rip + .Lc5243]
        vpsrlw  ymm2, ymm2, 3                   # q2 = x / 100
        vpmulhuw ymm3, ymm12, [rip + .Lc8389]
        vpsrlw  ymm3, ymm3, 7                   # q3 = x / 1000 = d3
        vpmullw ymm4, ymm1, [rip + .Lc10]
        vpsubw  ymm4, ymm12, ymm4               # d0 = x - 10 q1
        vpmullw ymm5, ymm2, [rip + .Lc10]
        vpsubw  ymm5, ymm1, ymm5                # d1 = q1 - 10 q2
        vpmullw ymm6, ymm3, [rip + .Lc10]
        vpsubw  ymm6, ymm2, ymm6                # d2 = q2 - 10 q3
        vpbroadcastd ymm7, [rsi + B_A]
        vpcmpeqd ymm4, ymm4, ymm7               # d_i == A
        vpcmpeqd ymm5, ymm5, ymm7
        vpcmpeqd ymm6, ymm6, ymm7
        vpcmpeqd ymm3, ymm3, ymm7
        vpcmpgtd ymm0, ymm12, [rip + .Lc9]      # ... and d_i is a digit of x (d0 always)
        vpand   ymm5, ymm5, ymm0
        vpcmpgtd ymm0, ymm12, [rip + .Lc99]
        vpand   ymm6, ymm6, ymm0
        vpcmpgtd ymm0, ymm12, [rip + .Lc999]
        vpand   ymm3, ymm3, ymm0
        vpbroadcastd ymm0, [rsi + B_D]          # (B-A) * 10^i where it applies
        vpand   ymm4, ymm4, ymm0
        vpbroadcastd ymm0, [rsi + B_D + 4]
        vpand   ymm5, ymm5, ymm0
        vpbroadcastd ymm0, [rsi + B_D + 8]
        vpand   ymm6, ymm6, ymm0
        vpbroadcastd ymm0, [rsi + B_D + 12]
        vpand   ymm3, ymm3, ymm0
        vpaddd  ymm4, ymm4, ymm5
        vpaddd  ymm6, ymm6, ymm3
        vpaddd  ymm0, ymm4, ymm6
        vpaddd  ymm0, ymm0, ymm12               # x with the digits replaced
        jmp     .L2_scatter
.L2_oct:                                        # decimal digits = octal digits
        vpand   ymm0, ymm12, [rip + .Lc7]
        vpsrld  ymm1, ymm12, 3
        vpand   ymm1, ymm1, [rip + .Lc7]
        vpmullw ymm1, ymm1, [rip + .Lc10]
        vpsrld  ymm2, ymm12, 6
        vpand   ymm2, ymm2, [rip + .Lc7]
        vpmullw ymm2, ymm2, [rip + .Lc100]
        vpsrld  ymm3, ymm12, 9
        vpand   ymm3, ymm3, [rip + .Lc7]
        vpmullw ymm3, ymm3, [rip + .Lc1000]
        vpaddd  ymm0, ymm0, ymm1
        vpaddd  ymm2, ymm2, ymm3
        vpaddd  ymm0, ymm0, ymm2
        vpcmpgtd ymm1, ymm12, [rip + .Lc4095]   # a fifth octal digit: result >= 10000
        vpand   ymm1, ymm1, ymm13
        vpor    ymm0, ymm0, ymm1
.L2_scatter:
        vpminud ymm0, ymm0, ymm13               # > 9999 -> 10000
        vpcmpeqd ymm1, ymm0, ymm13
        vpandn  ymm0, ymm1, ymm0                # -> 0, which is always visited
        xor     ecx, ecx                        # bit i set iff lane i is new; lane 7 first
        vptest  ymm0, ymm0
        jz      .L2_mask                        # every lane over 9999 (a quarter of them)
        vmovdqa [r9], ymm0                      # kept for the queue append below
        vextracti128 xmm2, ymm0, 1
        .irp    i, 7, 6, 5, 4, 3, 2, 1, 0
        .if     \i == 0
        vmovd   eax, xmm0
        .elseif \i < 4
        vpextrd eax, xmm0, \i
        .elseif \i == 4
        vmovd   eax, xmm2
        .else
        vpextrd eax, xmm2, \i-4
        .endif
        movzx   edx, byte ptr [r13 + rax]       # visited?  (a duplicate lane sees the
        mov     byte ptr [r13 + rax], 1         #  store of the lane before it)
        cmp     edx, 1                          # CF = (old == 0)
        adc     ecx, ecx                        # shift it into the mask
        .endr
.L2_mask:
        mov     byte ptr [r10], cl
        inc     r10
        add     r9, 32
        add     rsi, BT_STRIDE
        cmp     rsi, rbp
        jb      .L2_btn
        xor     r11d, STAGE_SWAP                # the other buffer holds the previous block
        call    .Lpush
        jmp     .L2_block

.L2_partial:                                    # fewer than 8 queued (rax), maybe none
        test    rax, rax
        jz      .L2_drain
        vmovd   xmm0, eax
        vpbroadcastd ymm0, xmm0
        vpcmpgtd ymm0, ymm0, ymm14              # lane valid iff idx < left
        vpand   ymm12, ymm0, [r14 + rbx*4]      # 0 in the spare lanes: nothing new there
        mov     rbx, r12                        # the block covers everything queued so far
        jmp     .L2_go
.L2_drain:                                      # queue empty: push the block just evaluated
        xor     r11d, STAGE_SWAP
        call    .Lpush
        vmovdqa [r15 + MASKS], ymm11            # both buffers are pushed now
        vmovdqa [r15 + MASKS + 32], ymm11
        cmp     rbx, r12
        jb      .L2_block
.L2_done:
        vextracti128 xmm0, ymm15, 1             # part 2 = sum of the lane sums
        vpaddd  xmm0, xmm0, xmm15
        vpshufd xmm1, xmm0, 0xee
        vpaddd  xmm0, xmm0, xmm1
        vpshufd xmm1, xmm0, 0x55
        vpaddd  xmm0, xmm0, xmm1
        vmovd   eax, xmm0
        mov     rdx, [rsp + 40]
        mov     [rdx], rax

        mov     rsp, [rsp + 56]
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        vzeroupper
        xor     eax, eax
        ret
        .size   day05_solve, .-day05_solve


        .type   .Lnum, @function
# eax = decimal number at rsi; rsi advanced past it.  Clobbers r8.
.Lnum:
        xor     eax, eax
.Lnum_loop:
        movzx   r8d, byte ptr [rsi]
        sub     r8d, '0'
        cmp     r8d, 9
        ja      .Lnum_done
        lea     eax, [rax + rax*4]
        lea     eax, [r8 + rax*2]
        inc     rsi
        jmp     .Lnum_loop
.Lnum_done:
        ret
        .size   .Lnum, .-.Lnum


        .type   .Lclear_vis, @function
# Zero the visited array.  Clobbers rax, rdx, ymm0.
.Lclear_vis:
        vpxor   ymm0, ymm0, ymm0
        lea     rax, [r15 + VIS]
        lea     rdx, [rax + VIS_BYTES]
.Lcv_loop:
        vmovdqa [rax], ymm0
        add     rax, 32
        cmp     rax, rdx
        jb      .Lcv_loop
        ret
        .size   .Lclear_vis, .-.Lclear_vis


        .type   .Leval, @function
# rax = button rsi applied to rdi (64-bit, no size limit).  Clobbers rcx, rdx, r10, r11.
.Leval:
        mov     eax, [rsi + B_TYPE]
        mov     ecx, [rsi + B_A]
        cmp     eax, T_MUL
        je      .Le_mul
        ja      .Le_more
        lea     rax, [rdi + rdi*4]              # [A]: x*10 + A
        lea     rax, [rcx + rax*2]
        ret
.Le_mul:
        mov     rax, rdi                        # [*A]
        imul    rax, rcx
        ret
.Le_more:
        cmp     eax, T_DIV
        jne     .Le_more2
        mov     rax, rdi                        # [/A], [bksp]
        xor     edx, edx
        div     rcx
        ret
.Le_more2:
        mov     rax, rdi
        mov     r10d, 1                         # place value
        xor     r11d, r11d                      # result
        cmp     dword ptr [rsi + B_TYPE], T_OCT
        je      .Le_oct
.Le_repl:                                       # [A->B], digit by digit; 0 is the digit 0
        xor     edx, edx
        div     qword ptr [rip + .Lq10]
        cmp     rdx, rcx
        cmove   edx, dword ptr [rsi + B_B]
        imul    rdx, r10
        add     r11, rdx
        lea     r10, [r10 + r10*4]
        add     r10, r10
        test    rax, rax
        jnz     .Le_repl
        mov     rax, r11
        ret
.Le_oct:                                        # [oct]: octal digits read as decimal
        mov     rdx, rax
        and     edx, 7
        shr     rax, 3
        imul    rdx, r10
        add     r11, rdx
        lea     r10, [r10 + r10*4]
        add     r10, r10
        test    rax, rax
        jnz     .Le_oct
        mov     rax, r11
        ret
        .size   .Leval, .-.Leval


        .type   .Lins1, @function
# Part 1 insert of rdi: add it to the sum r12 if unseen.  Clobbers rax, rcx; keeps rdi.
.Lins1:
        cmp     rdi, LIMIT
        jae     .Lins1_big
        cmp     byte ptr [r15 + VIS + rdi], 0
        jne     .Lins1_ret
        mov     byte ptr [r15 + VIS + rdi], 1
        add     r12, rdi
.Lins1_ret:
        ret
.Lins1_big:                                     # >= 10000: linear list (a handful at most)
        lea     rax, [r15 + BIG]
        xor     ecx, ecx
.Lins1_scan:
        cmp     rcx, r13
        jae     .Lins1_add
        cmp     [rax + rcx*8], rdi
        je      .Lins1_ret
        inc     rcx
        jmp     .Lins1_scan
.Lins1_add:
        cmp     r13, BIG_MAX
        jae     .Lins1_ret                      # cannot happen: at most 820 values exist
        mov     [rax + r13*8], rdi
        inc     r13
        add     r12, rdi
        ret
        .size   .Lins1, .-.Lins1


        .type   .Lpush, @function
# Append the new lanes of stage buffer r11 to the queue: bit 8k+i of the block's mask
# bytes is set iff dword 8k+i of the stage is a value seen for the first time, and a
# block has only about eight of those among its 72 lanes, so walk the set bits.
# Clobbers rax, rcx, rdx, rdi.
#
# A block's pushes are issued only after the *next* block's visited-byte loads
# (double buffering): the queue store addresses hang off the tail, i.e. off every
# visited lookup of their block, and a load that has ever aliased a store (duplicate
# lanes do) waits for all older store addresses.  Pushing a block late keeps those
# slow addresses out of the next block's way.
.Lpush:
        mov     rdi, r11
        shr     rdi, 5
        add     rdi, r15                        # masks of this buffer - MASKS
        xor     ecx, ecx                        # mask qword index
.Lpush_word:
        mov     rax, [rdi + MASKS + rcx*8]
        test    rax, rax
        jz      .Lpush_next
        mov     [rsp + 8], rcx                  # the caller's [rsp] slot: free scratch
        shl     rcx, 8
        lea     rdx, [r15 + STAGE + rcx]
        add     rdx, r11                        # stage dwords of lane 0 of this qword
.Lpush_bit:
        tzcnt   rcx, rax                        # lane 8k+i, as an index into the stage
        blsr    rax, rax
        mov     ecx, [rdx + rcx*4]
        mov     [r14 + r12*4], ecx
        inc     r12
        test    rax, rax
        jnz     .Lpush_bit
        mov     rcx, [rsp + 8]
.Lpush_next:
        inc     ecx
        cmp     ecx, r8d
        jb      .Lpush_word
        ret
        .size   .Lpush, .-.Lpush


        .globl  day05_free
        .type   day05_free, @function
# void day05_free(void *h)
day05_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day05_free, .-day05_free


        .section .rodata
.Lhandlers:                                     # indexed by T_*, relative to this table
        .int    .L2_append - .Lhandlers
        .int    .L2_mul - .Lhandlers
        .int    .L2_div - .Lhandlers
        .int    .L2_repl - .Lhandlers
        .int    .L2_oct - .Lhandlers
        .p2align 5
.Lidx8:   .int 0, 1, 2, 3, 4, 5, 6, 7
.Lc10000: .int 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000
# 16-bit reciprocals, used on dword lanes whose high halves are zero (also the word
# multiplier constants below: the high word of each dword is a zero multiplier)
.Lc52429: .int 52429, 52429, 52429, 52429, 52429, 52429, 52429, 52429   # x/10:   >>16 >>3
.Lc5243:  .int 5243, 5243, 5243, 5243, 5243, 5243, 5243, 5243           # x/100:  >>16 >>3
.Lc8389:  .int 8389, 8389, 8389, 8389, 8389, 8389, 8389, 8389           # x/1000: >>16 >>7
.Lc1000:  .int 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000
.Lc100:   .int 100, 100, 100, 100, 100, 100, 100, 100
.Lc10:    .int 10, 10, 10, 10, 10, 10, 10, 10
.Lc999:   .int 999, 999, 999, 999, 999, 999, 999, 999
.Lc99:    .int 99, 99, 99, 99, 99, 99, 99, 99
.Lc9:     .int 9, 9, 9, 9, 9, 9, 9, 9
.Lc7:     .int 7, 7, 7, 7, 7, 7, 7, 7
.Lc4095:  .int 4095, 4095, 4095, 4095, 4095, 4095, 4095, 4095
.Lq10:    .quad 10

        .section .note.GNU-stack,"",@progbits
