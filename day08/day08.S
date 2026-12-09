# day08.S -- AoC 2026 day 8 "Neutrino Pass", x86-64 AVX2 + FMA, no libc.
#
# Exports the aoc.h contract: day08_load / day08_solve / day08_free, plus
#   const char *day08_text(void *h, int part)     the password of part 1 or 2 as letters
# for the standalone driver.
#
# The input is three lines:  "Seed: <letters>", "Password start: S", "Password length: L".
# A seed of k letters is extended step by step: step N copies the N letters starting at
# the Nth letter, reversed, to the end.  The password is the L letters from position S
# (part 1) and from position S + 10^14 (part 2).
#
# Both answers are strings, so the harness's int64 holds each letter's 0-based position
# in the seed as a decimal digit (seed hqrnpjkg, password "pq..." -> 41...).  The letters
# themselves are kept in the handle for day08_text.
#
# Nothing is extended.  After step N-1 the string has k + N(N-1)/2 letters, so the letter
# at 0-based position p (p >= k) was appended by the step N with
#     k + N(N-1)/2  <=  p  <  k + N(N+1)/2,
# as a mirror of the window s[N-1 .. 2N-2]:  letter p is letter
#     p' = (2N-2) - (p - k - N(N-1)/2).
# p is about N^2/2 and p' is below 2N, so every hop takes a square root of the position:
# 10^14 reaches the seed in five or six hops, the part 1 positions in three or four.
#
# Everything is done in double precision, four positions per ymm: every value involved
# (positions below 2^50, 8m+1, N(N-1)) is an integer below 2^53 and therefore exact.
# N itself is floor((1 + sqrt(8m+1)) / 2) with m = p - k.  The floor is exact without a
# fixup: if 8m+1 is the square (2N-1)^2 the sqrt is exact, otherwise it differs from the
# nearest such square by at least 8 (both are 1 mod 8), so sqrt(8m+1) is at least
# 8/(2*sqrt(8m+1)) > 1e-7 away from an odd integer, far more than the half-ulp error of
# vsqrtpd on values below 3e7.  (day08.py's test checks this exhaustively below 2e5 and
# at the puzzle's positions; a longer run held for 2e6 random positions below 2^50.)
#
# The L positions of each part are lanes of an array of doubles; a hop iteration runs
# over the array (independent 4-lane chains, so the square roots pipeline), blending
# lanes that have already reached the seed (p < k) back to their value, skipping a
# vector whose four lanes are all there (the part 1 lanes finish two hops before part
# 2's), and stops when no lane is active.  The lanes are then converted to integers,
# which are the seed positions: the letters and the digit encoding follow with one
# scalar pass.  About 200 ns for both parts; the harness reports 0.5 us.
#
# Handle layout (one anonymous mmap, page aligned, zero filled):
#   [0]      maplen   qword
#   [8]      n        qword, bytes of text
#   [16]     seed     qword, address of the seed inside text   (set by solve)
#   [24]     k        qword, seed length                        (set by solve)
#   [32]     len      qword, password length                    (set by solve)
#   [0x40]   text1    32 bytes, part 1 password, NUL terminated (set by solve)
#   [0x60]   text2    32 bytes, part 2 password
#   [0x100]  lanes    48 doubles: part 1 positions, then part 2's, zero padded to 4
#   [0x280]  idx      48 dwords: the lanes as integers once resolved
#   [0x400]  text     n bytes of input followed by >= 64 zero bytes
#
# Error codes from solve: 1 a field is missing, 2 seed empty or longer than 10 letters
#   (the digit encoding), 3 length 0 or more than 18 (int64), 4 start 0 or a position
#   at or above 2^50 (double precision).

        .set    H_MAPLEN,   0
        .set    H_N,        8
        .set    H_SEED,     16
        .set    H_K,        24
        .set    H_LEN,      32
        .set    H_TEXT1,    0x40
        .set    H_TEXT2,    0x60
        .set    LANES,      0x100
        .set    IDX,        0x280
        .set    TEXT,       0x400
        .set    MAX_K,      10
        .set    MAX_LEN,    18
        .set    PART2,      100000000000000
        .set    MAX_POS,    1 << 50

        .intel_syntax noprefix
        .text

        .globl  day08_load
        .type   day08_load, @function
# void *day08_load(const char *path)
day08_load:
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

        lea     r14, [r12 + TEXT + 64 + 4095]   # header + text + slack, page rounded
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
        .size   day08_load, .-day08_load


# Parsing helpers.  r8 is the cursor, r9 the end of the text; the text is followed by
# zero bytes, so the letter and digit loops stop there by themselves.
        .macro  FIELD                           # skip past the next ':' and any spaces
1:      cmp     r8, r9
        jae     .Lerr1
        movzx   eax, byte ptr [r8]
        inc     r8
        cmp     eax, ':'
        jne     1b
2:      cmp     byte ptr [r8], ' '
        jne     3f
        inc     r8
        jmp     2b
3:
        .endm

        .macro  NUMBER dst                      # decimal digits at the cursor
        xor     \dst, \dst
1:      movzx   eax, byte ptr [r8]
        sub     eax, '0'
        cmp     eax, 9
        ja      2f
        imul    \dst, \dst, 10
        add     \dst, rax
        inc     r8
        jmp     1b
2:
        .endm


        .globl  day08_solve
        .type   day08_solve, @function
# int day08_solve(void *h, int64_t *part1, int64_t *part2)
day08_solve:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        mov     r14, rdi                        # h
        mov     r15, rsi                        # &part1
        mov     r13, rdx                        # &part2

# ---- parse the three fields
        lea     r8, [r14 + TEXT]
        mov     r9, [r14 + H_N]
        add     r9, r8
        FIELD
        mov     r10, r8                         # seed
.Lseed:
        movzx   eax, byte ptr [r8]
        sub     eax, 'a'
        cmp     eax, 25
        ja      .Lseed_end
        inc     r8
        jmp     .Lseed
.Lseed_end:
        mov     r11, r8
        sub     r11, r10                        # k
        FIELD
        NUMBER  r12                             # start
        FIELD
        NUMBER  rbx                             # length

        lea     rax, [r11 - 1]
        cmp     rax, MAX_K - 1                  # 1 <= k <= 10
        ja      .Lerr2
        lea     rax, [rbx - 1]
        cmp     rax, MAX_LEN - 1                # 1 <= len <= 18
        ja      .Lerr3
        test    r12, r12
        jz      .Lerr4
        mov     rax, PART2
        add     rax, r12
        add     rax, rbx
        mov     rcx, MAX_POS
        cmp     rax, rcx                        # start + 10^14 + len < 2^50
        jae     .Lerr4
        mov     [r14 + H_SEED], r10
        mov     [r14 + H_K], r11
        mov     [r14 + H_LEN], rbx

# ---- lanes: the 0-based positions of both parts as doubles
        lea     rdi, [r14 + LANES]
        lea     rax, [r12 - 1]                  # part 1: start-1 .. start-2+len
        mov     rcx, rbx
.Lfill1:
        vcvtsi2sd xmm0, xmm0, rax
        vmovsd  [rdi], xmm0
        add     rdi, 8
        inc     rax
        dec     rcx
        jnz     .Lfill1
        mov     rax, PART2
        lea     rax, [rax + r12 - 1]            # part 2: the same, 10^14 further on
        mov     rcx, rbx
.Lfill2:
        vcvtsi2sd xmm0, xmm0, rax
        vmovsd  [rdi], xmm0
        add     rdi, 8
        inc     rax
        dec     rcx
        jnz     .Lfill2
        vxorpd  xmm0, xmm0, xmm0                # pad to a multiple of 4: 0 < k is inactive
        vmovsd  [rdi], xmm0
        vmovsd  [rdi + 8], xmm0
        vmovsd  [rdi + 16], xmm0
        lea     r10, [rbx*2 + 3]
        shr     r10, 2                          # vectors of 4 lanes

        vcvtsi2sd xmm9, xmm9, r11
        vbroadcastsd ymm9, xmm9                 # k
        vbroadcastsd ymm10, [rip + .Lone]
        vbroadcastsd ymm11, [rip + .Lhalf]
        vbroadcastsd ymm12, [rip + .Leight]
        vxorpd  ymm13, ymm13, ymm13             # 0

# ---- hop every active lane back to the position it was copied from, until none is
.Lhop:
        xor     r8d, r8d                        # any lane still at or past the seed?
        lea     rsi, [r14 + LANES]
        mov     ecx, r10d
.Lvec:
        vmovapd ymm0, [rsi]                     # p
        vcmppd  ymm1, ymm0, ymm9, 13            # active: p >= k   (GE_OS)
        vmovmskpd eax, ymm1
        test    eax, eax
        jz      .Lvec_next                      # all four lanes are in the seed already
        or      r8d, eax
        vsubpd  ymm2, ymm0, ymm9                # m = p - k
        vmaxpd  ymm2, ymm2, ymm13               # inactive lanes: 0, not a NaN below
        vmulpd  ymm3, ymm2, ymm12
        vaddpd  ymm3, ymm3, ymm10               # 8m + 1 = (2N-1)^2 + 8(m - N(N-1)/2)
        vsqrtpd ymm3, ymm3
        vaddpd  ymm3, ymm3, ymm10
        vmulpd  ymm3, ymm3, ymm11
        vroundpd ymm3, ymm3, 9                  # N = floor((1 + sqrt) / 2), exact
        vsubpd  ymm4, ymm3, ymm10               # N - 1
        vmulpd  ymm5, ymm3, ymm4                # N(N-1)
        vaddpd  ymm4, ymm4, ymm4                # 2N - 2: the end of the copied window
        vfmadd231pd ymm4, ymm5, ymm11           # + N(N-1)/2: the start of step N's block
        vsubpd  ymm4, ymm4, ymm2                # p' = 2N-2 - (m - N(N-1)/2)
        vblendvpd ymm0, ymm0, ymm4, ymm1        # active lanes hop, the rest stay
        vmovapd [rsi], ymm0
.Lvec_next:
        add     rsi, 32
        dec     ecx
        jnz     .Lvec
        test    r8d, r8d
        jnz     .Lhop

# ---- the lanes are now seed positions: letters and the digit encoding
        lea     rsi, [r14 + LANES]
        lea     rdi, [r14 + IDX]
        mov     ecx, r10d
.Lcvt:
        vcvttpd2dq xmm0, ymmword ptr [rsi]
        vmovdqa [rdi], xmm0
        add     rsi, 32
        add     rdi, 16
        dec     ecx
        jnz     .Lcvt

        mov     r10, [r14 + H_SEED]
        lea     rsi, [r14 + IDX]
        lea     rdi, [r14 + H_TEXT1]
        xor     eax, eax
        mov     rcx, rbx
.Ldec1:
        mov     edx, [rsi]
        lea     rax, [rax + rax*4]
        add     rax, rax
        add     rax, rdx                        # answer = answer*10 + position
        movzx   edx, byte ptr [r10 + rdx]
        mov     [rdi], dl
        inc     rdi
        add     rsi, 4
        dec     rcx
        jnz     .Ldec1
        mov     byte ptr [rdi], 0
        mov     [r15], rax

        lea     rdi, [r14 + H_TEXT2]
        xor     eax, eax
        mov     rcx, rbx
.Ldec2:
        mov     edx, [rsi]
        lea     rax, [rax + rax*4]
        add     rax, rax
        add     rax, rdx
        movzx   edx, byte ptr [r10 + rdx]
        mov     [rdi], dl
        inc     rdi
        add     rsi, 4
        dec     rcx
        jnz     .Ldec2
        mov     byte ptr [rdi], 0
        mov     [r13], rax

        vzeroupper
        xor     eax, eax
.Lsolve_ret:
        pop     r15
        pop     r14
        pop     r13
        pop     r12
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
        .size   day08_solve, .-day08_solve


        .globl  day08_text
        .type   day08_text, @function
# const char *day08_text(void *h, int part)     part 1 or 2; valid after a solve
day08_text:
        lea     rax, [rdi + H_TEXT1]
        lea     rcx, [rdi + H_TEXT2]
        cmp     esi, 2
        cmove   rax, rcx
        ret
        .size   day08_text, .-day08_text


        .globl  day08_free
        .type   day08_free, @function
# void day08_free(void *h)
day08_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day08_free, .-day08_free


        .section .rodata
.Lone:   .double 1.0
.Lhalf:  .double 0.5
.Leight: .double 8.0

        .section .note.GNU-stack,"",@progbits
