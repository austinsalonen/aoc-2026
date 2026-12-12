# day08.S -- AoC 2026 day 8 "Neutrino Pass", x86-64 AVX-512 (F/DQ/BW/VBMI) + FMA, no libc.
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
# Everything is done in double precision, eight positions per zmm: every value involved
# (positions below 2^50, 8m+1, N(N-1)) is an integer below 2^53 and therefore exact.
# N itself is floor((1 + sqrt(8m+1)) / 2) with m = p - k.  The floor is exact without a
# fixup: if 8m+1 is the square (2N-1)^2 the sqrt is exact, otherwise it differs from the
# nearest such square by at least 8 (both are 1 mod 8), so sqrt(8m+1) is at least
# 8/(2*sqrt(8m+1)) > 1e-7 away from an odd integer, far more than the half-ulp error of
# vsqrtpd on values below 3e7.  (day08.py's test checks this exhaustively below 2e5 and
# at the puzzle's positions; a longer run held for 2e6 random positions below 2^50.)
#
# The L positions of each part are lanes of five zmm registers (part 1, then part 2,
# then zero padding, which is below k and never moves).  A hop updates the active lanes
# under a mask and skips a register with no active lane: on the AMD Ryzen 7 255 (Zen 4)
# a zmm vsqrtpd occupies the square-root unit for 16 cycles, so the part 1
# lanes, which reach the seed two hops before part 2's, and the padding must not pay
# for it.  The resolved lanes are converted to integers (vcvttpd2qq), packed to bytes
# (vpmovqb); one vpermb on the seed gives the letters, and the digit encoding is a
# vpermb that right-aligns each part's digits in 24 bytes, then vpmaddubsw, vpmaddwd,
# vpmuludq (8 digits per qword) and vpmullq by 10^16, 10^8, 1.  About 105 ns for both
# parts (it was 143 ns as AVX2 on this machine); the harness reports 0.1 us.
#
# Handle layout (one anonymous mmap, page aligned, zero filled):
#   [0]      maplen   qword
#   [8]      n        qword, bytes of text
#   [16]     seed     qword, address of the seed inside text   (set by solve)
#   [24]     k        qword, seed length                        (set by solve)
#   [32]     len      qword, password length                    (set by solve)
#   [0x40]   text1    32 bytes, part 1 password, NUL terminated (set by solve)
#   [0x60]   text2    32 bytes, part 2 password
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

# ---- lanes: the 0-based positions of both parts as doubles, in five zmm (40 lanes:
# part 1's len, then part 2's, then zeros, which are below k and so never hop)
        lea     rax, [r12 - 1]
        vpbroadcastq zmm27, rax                 # part 1: start-1 + i
        vpbroadcastq zmm28, rbx                 # len
        mov     rax, PART2
        sub     rax, rbx
        vpbroadcastq zmm29, rax                 # part 2: lane len + i is 10^14 further on
        lea     rax, [rbx + rbx]
        vpbroadcastq zmm30, rax                 # 2 len
        vmovdqa64 zmm1, [rip + .Liota + 0]
        vpaddq  zmm2, zmm1, zmm27
        vpcmpuq k2, zmm1, zmm28, 5              # lane >= len: part 2
        vpaddq  zmm2{k2}, zmm2, zmm29
        vpcmpuq k3, zmm1, zmm30, 1              # lane < 2 len
        vcvtqq2pd zmm16{k3}{z}, zmm2
        vmovdqa64 zmm1, [rip + .Liota + 64]
        vpaddq  zmm2, zmm1, zmm27
        vpcmpuq k2, zmm1, zmm28, 5              # lane >= len: part 2
        vpaddq  zmm2{k2}, zmm2, zmm29
        vpcmpuq k3, zmm1, zmm30, 1              # lane < 2 len
        vcvtqq2pd zmm17{k3}{z}, zmm2
        vmovdqa64 zmm1, [rip + .Liota + 128]
        vpaddq  zmm2, zmm1, zmm27
        vpcmpuq k2, zmm1, zmm28, 5              # lane >= len: part 2
        vpaddq  zmm2{k2}, zmm2, zmm29
        vpcmpuq k3, zmm1, zmm30, 1              # lane < 2 len
        vcvtqq2pd zmm18{k3}{z}, zmm2
        vmovdqa64 zmm1, [rip + .Liota + 192]
        vpaddq  zmm2, zmm1, zmm27
        vpcmpuq k2, zmm1, zmm28, 5              # lane >= len: part 2
        vpaddq  zmm2{k2}, zmm2, zmm29
        vpcmpuq k3, zmm1, zmm30, 1              # lane < 2 len
        vcvtqq2pd zmm19{k3}{z}, zmm2
        vmovdqa64 zmm1, [rip + .Liota + 256]
        vpaddq  zmm2, zmm1, zmm27
        vpcmpuq k2, zmm1, zmm28, 5              # lane >= len: part 2
        vpaddq  zmm2{k2}, zmm2, zmm29
        vpcmpuq k3, zmm1, zmm30, 1              # lane < 2 len
        vcvtqq2pd zmm20{k3}{z}, zmm2

        vcvtsi2sd xmm21, xmm21, r11
        vbroadcastsd zmm21, xmm21               # k
        vbroadcastsd zmm22, [rip + .Leight]
        vbroadcastsd zmm23, [rip + .Lone]
        vfnmadd231pd zmm23, zmm22, zmm21        # 1 - 8k
        vbroadcastsd zmm24, [rip + .Lhalf]
        vbroadcastsd zmm25, [rip + .Lthreehalf]
        vbroadcastsd zmm26, [rip + .Lminus2]
        vaddpd  zmm26, zmm26, zmm21             # k - 2

# ---- hop every active lane back to the position it was copied from, until none is.
# One hop is a chain of six dependent operations (fma, sqrt, fma, floor, fma, fma); the
# five vectors are independent, inactive lanes are masked off (k) and a vector with no
# active lane is skipped.
#   N  = floor(0.5 * sqrt(8m + 1) + 0.5),  m = p - k,  8m + 1 = 8p + (1 - 8k)
#   p' = (2N-2) - (m - N(N-1)/2) = N * (N/2 + 3/2) + (k - 2 - p)
        .macro  ACTIVE p, k
        vcmppd  \k, \p, zmm21, 13               # active: p >= k   (GE_OS)
        .endm
        .macro  HOP p, k, m, t, n
        kortestb \k, \k                         # all 8 lanes in the seed: skip (vsqrtpd zmm
        jz      1f                              #   costs 16 cycles a vector on Zen 4)
        vmovapd \t, \p
        vfmadd213pd \t, zmm22, zmm23            # 8m + 1 = 8p + (1 - 8k)
        vsubpd  \m, zmm26, \p                   # -2 - m = (k - 2) - p
        vsqrtpd \t, \t                          # (NaN in inactive lanes: masked off below)
        vfmadd213pd \t, zmm24, zmm24            # (sqrt + 1) / 2
        vrndscalepd \n, \t, 9                   # N, floor (exact, see above)
        vmovapd \t, \n
        vfmadd213pd \t, zmm24, zmm25            # N/2 + 3/2
        vfmadd213pd \t, \n, \m                  # p'  (every term an integer < 2^53: exact)
        vmovapd \p{\k}, \t                      # active lanes hop, the rest stay
1:
        .endm
        ACTIVE  zmm16, k1
        ACTIVE  zmm17, k2
        ACTIVE  zmm18, k3
        ACTIVE  zmm19, k4
        ACTIVE  zmm20, k5
.Lhop:
        HOP     zmm16, k1, zmm0, zmm1, zmm2
        HOP     zmm17, k2, zmm3, zmm4, zmm5
        HOP     zmm18, k3, zmm6, zmm7, zmm8
        HOP     zmm19, k4, zmm9, zmm10, zmm11
        HOP     zmm20, k5, zmm12, zmm13, zmm14
        ACTIVE  zmm16, k1
        ACTIVE  zmm17, k2
        ACTIVE  zmm18, k3
        ACTIVE  zmm19, k4
        ACTIVE  zmm20, k5
        korb    k6, k1, k2
        korb    k7, k3, k4
        korb    k6, k6, k7
        kortestb k6, k5
        jnz     .Lhop

# ---- the lanes are now seed positions: letters (vpermb on the seed) and the digit
# encoding (vpermb right-aligns each part's digits in 24 bytes, then vpmaddubsw,
# vpmaddwd and vpmuludq turn every 8 digits into a qword, vpmullq weighs the three)
        vcvttpd2qq zmm0, zmm16
        vpmovqb xmm0, zmm0
        vcvttpd2qq zmm1, zmm17
        vpmovqb xmm1, zmm1
        vcvttpd2qq zmm2, zmm18
        vpmovqb xmm2, zmm2
        vcvttpd2qq zmm3, zmm19
        vpmovqb xmm3, zmm3
        vcvttpd2qq zmm4, zmm20
        vpmovqb xmm4, zmm4
        vpunpcklqdq xmm0, xmm0, xmm1
        vpunpcklqdq xmm2, xmm2, xmm3
        vinserti32x4 zmm0, zmm0, xmm2, 1
        vinserti32x4 zmm0, zmm0, xmm4, 2        # bytes 0..39: the seed positions
        vmovdqu8 zmm1, [r10]                    # the seed (zero padded)
        vpermb  zmm1, zmm0, zmm1                # the letters
        mov     rax, -1
        bzhi    rcx, rax, rbx
        kmovq   k1, rcx                         # bytes 0 .. len-1
        lea     rdx, [rbx + rbx]
        bzhi    rdx, rax, rdx
        andn    rdx, rcx, rdx
        kmovq   k2, rdx                         # bytes len .. 2 len - 1
        vmovdqu8 [r14 + H_TEXT1]{k1}, zmm1
        mov     byte ptr [r14 + H_TEXT1 + rbx], 0
        lea     rdi, [r14 + H_TEXT2]
        sub     rdi, rbx
        vmovdqu8 [rdi]{k2}, zmm1                # part 2's letters land at text2
        mov     byte ptr [r14 + H_TEXT2 + rbx], 0

        mov     eax, 24
        sub     eax, ebx
        vpbroadcastb zmm2, eax                  # 24 - len
        vmovdqa64 zmm3, [rip + .Lb31]           # byte b: b & 31
        vpsubb  zmm3, zmm3, zmm2                # digit index within the part
        vpxord  zmm4, zmm4, zmm4
        vpcmpb  k3, zmm3, zmm4, 5               # >= 0
        kmovq   k4, [rip + .Lk24]               # bytes b & 31 < 24
        kandq   k3, k3, k4
        vpbroadcastb zmm2, ebx
        kmovq   k4, [rip + .Lkhi]               # bytes 32..63: part 2, lanes from len on
        vpaddb  zmm3{k4}, zmm3, zmm2
        vpermb  zmm0{k3}{z}, zmm3, zmm0         # 24 digits per part, right aligned
        vpmaddubsw zmm0, zmm0, [rip + .Lw10]
        vpmaddwd zmm0, zmm0, [rip + .Lw100]
        vpmuludq zmm1, zmm0, [rip + .Lq10000]{1to8}
        vpsrlq  zmm0, zmm0, 32
        vpaddq  zmm0, zmm0, zmm1                # qwords 0-2 part 1, 4-6 part 2: 8 digits each
        vpmullq zmm0, zmm0, [rip + .Lweights]
        vextracti64x4 ymm1, zmm0, 1
        vextracti128 xmm2, ymm0, 1
        vextracti128 xmm3, ymm1, 1
        vpaddq  xmm0, xmm0, xmm2
        vpaddq  xmm1, xmm1, xmm3
        vpunpcklqdq xmm2, xmm0, xmm1
        vpunpckhqdq xmm3, xmm0, xmm1
        vpaddq  xmm0, xmm2, xmm3
        vmovq   [r15], xmm0
        vpextrq [r13], xmm0, 1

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
.Lthreehalf: .double 1.5
.Lminus2: .double -2.0
.Lq10000: .quad 10000
.Lk24:   .quad 0x00ffffff00ffffff
.Lkhi:   .quad 0xffffffff00000000
        .p2align 6
.Liota:  .quad 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .quad 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .quad 32, 33, 34, 35, 36, 37, 38, 39
.Lb31:   .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .byte 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .byte 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .byte 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
.Lw10:   .rept 32
        .byte 10, 1
        .endr
.Lw100:  .rept 16
        .word 100, 1
        .endr
.Lweights: .quad 10000000000000000, 100000000, 1, 0, 10000000000000000, 100000000, 1, 0

        .section .note.GNU-stack,"",@progbits
