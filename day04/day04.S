# day04.S -- AoC 2026 day 4 "Perilous Pier", x86-64 AVX-512 (F/BW/VL/VBMI) + BMI, no libc.
#
# Exports the aoc.h contract: day04_load / day04_solve / day04_free.
#
# A barcode can be printed with p instructions iff every pair of known colours at
# positions i == j (mod p) agree ('?' is compatible with everything, but it does
# not make compatibility transitive, so neighbours alone are not enough).  The
# cost of a barcode is its smallest such p; p = length always works.
#
# day04_solve (written for an AMD Ryzen 7 255, Zen 4, where a zmm op costs two ymm
# ops, so the wins come from new instructions and from doing less work, not width):
#   Pass 1: a table of line starts (16-bit words) from vpcmpeqb masks and two
#     vpcompressw per 64 bytes.  It removes the serial "find the next line" chain.
#   Pass 2, part 1 (every line is at most 8 bytes; a longer one, or an input of 64 KB
#     or more, sends the whole solve to the AVX2 code below):  eight lines per step
#     are gathered into the qword lanes of a zmm with one vpermi2b from the 128 bytes
#     at the first line's start, mapped to complement one-hot bytes (0x3f ^ 1<<colour,
#     '?' = 0), appended to the part 2 string (vpcompressb into a register, plain
#     store) and transposed 8x8 bytewise (vpermb).  Eight steps and an 8x8 qword
#     transpose later, register P_b holds character b of 64 lines, so a residue class
#     of period p is an OR of whole registers, and it holds two colours iff the OR
#     is 0x3f (one vpcmpeqb into a 64-line mask).  The per-period fail masks give
#     sum(cost) = sum over q = 0..7 of popcount(lines where no p <= q fits).
#   Part 2 (AND encoding: colours one-hot, '?' = 0x3f, so a residue class is
#     consistent iff the AND of its bytes is nonzero): for p = 1, 2, ... one masked
#     vptestnmb of S[0..31] against S[p..p+31] kills almost every p; a survivor is
#     retested on 64 bytes and then fully checked by AND-folding the string as rows
#     of width p (O(n) per check instead of O(n^2 / p)).
#
# .Lslow_solve, the original AVX2 version, kept as the fallback:
# Part 1 (every line of the input is at most 8 bytes, so a line fits a qword):
#   lines are gathered four at a time into the qword lanes of a ymm (the bytes
#   past each end zeroed with bzhi), then mapped to one-hot colour bits (r=1 o=2 y=4
#   g=8 b=16 v=32, '?' -> 0) via the day 2 nibble key (c ^ c>>1) & 15 and a pshufb
#   table.  For period p the residue classes are OR-folded with qword shifts,
#       F = W | W>>8p | W>>16p | ...
#   and p fits iff no byte of F has two bits set:  ((F | 0x80..) - 0x01..) & F == 0.
#   The candidates p = 7..1
#   are tested in that order and each fitting p is blended into a per-lane cost,
#   so the smallest wins (8 if none fit); the lane costs are summed at the end.
#   Longer lines (none in this input, but the example has one) use the general
#   routine below.  The same pass appends every barcode to a scratch buffer.
# Part 2: the cost of all barcodes concatenated (the scratch buffer).  General
#   routine: for p = 1, 2, ...: compare S[i] with S[i+kp], k = 1, 2, ..., 32 bytes
#   at a time (conflict iff neither is '?' and they differ), giving up on p at the
#   first conflict.  Two thirds of the bytes are '?', yet almost every p still dies
#   in its first vector compare, so only the answer itself costs O(n^2/p).
#
# Handle layout (one anonymous mmap, page aligned, zero filled):
#   [0]  n            qword, bytes of input incl. one appended final '\n'
#   [8]  maplen       qword
#   [16] catoff       qword, offset of the concatenation buffer
#   [24] nsoff        qword, offset of the line-start table (AVX-512 path)
#   [64] data         n bytes, followed by >= 128 zero bytes
#   [catoff] cat      room for n bytes + 192 of slack (part 2 reads past the end)
#   [nsoff] ns        room for n + 2 words + 192 bytes of slack

        .intel_syntax noprefix
        .text

        .globl  day04_load
        .type   day04_load, @function
# void *day04_load(const char *path)
day04_load:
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

        lea     r13, [r12 + 1 + 128 + 63]       # data room: size + '\n' + 128 pad, 64 rounded
        and     r13, -64
        add     r13, 64                         # catoff = header + data room
        lea     rax, [r12 + 192 + 63]
        and     rax, -64
        add     rax, r13                        # nsoff = catoff + cat room (n + 192, 64 rounded)
        mov     [rsp], rax                      # (st_size already read: reuse the stat buffer)
        lea     r14, [rax + 2*r12 + 512 + 4095] # + ns room, page rounded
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
        mov     r15, rax                        # buf
        mov     [r15 + 8], r14
        mov     [r15 + 16], r13
        mov     rax, [rsp]
        mov     [r15 + 24], rax

        xor     r13d, r13d                      # bytes read so far
.Lread:
        cmp     r13, r12
        jae     .Lread_done
        xor     eax, eax                        # read(fd, buf+64+got, size-got)
        mov     edi, ebx
        lea     rsi, [r15 + 64 + r13]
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

.Lstrip:                                        # drop trailing whitespace (bytes <= ' '), zero it
        test    r13, r13
        jz      .Lstrip_done
        cmp     byte ptr [r15 + 64 + r13 - 1], 0x20     # ' '
        ja      .Lstrip_done
        mov     byte ptr [r15 + 64 + r13 - 1], 0        # the block scan must not see it
        dec     r13
        jmp     .Lstrip
.Lstrip_done:
        mov     byte ptr [r15 + 64 + r13], 0x0a     # '\n' # terminate the last line
        inc     r13
        mov     [r15], r13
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
        .size   day04_load, .-day04_load


# One period test on the four folded words F (ymm1): lanes whose bytes all have at
# most one bit set take the value p (from the broadcast table) in the result ymm7.
        .macro  PASSV p
        vpor    ymm2, ymm1, ymm10               # F | 0x80..
        vpsubb  ymm2, ymm2, ymm9                # - 0x01..  (no lane borrows)
        vpand   ymm2, ymm2, ymm1                # & F: nonzero iff some byte has 2 bits
        vpcmpeqq ymm2, ymm2, ymm6               # lane fits
        vpblendvb ymm7, ymm7, [rip + .Lq1 + 32*(\p-1)], ymm2
        .endm

        .globl  day04_solve
        .type   day04_solve, @function
# int day04_solve(void *h, int64_t *part1, int64_t *part2)
# AVX-512 (F/BW/VL/VBMI/VBMI2) path.  Falls back to .Lslow_solve if a line is longer
# than 8 bytes (the puzzle's example has one; the input has none).
day04_solve:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        push    rdi                             # [rsp+16] handle
        push    rsi                             # [rsp+8]  part1 out
        push    rdx                             # [rsp]    part2 out

        lea     r9, [rdi + 64]                  # data
        mov     r8, [rdi]                       # n (incl. the final '\n')
        cmp     r8, 65000                       # line starts are 16-bit words
        jae     .Lbail
        mov     r10, [rdi + 16]
        add     r10, rdi                        # cat: append pointer
        mov     r11, [rdi + 24]
        add     r11, rdi                        # ns: line-start table
        mov     r14, -1

        vpbroadcastb    zmm15, byte ptr [rip + .Lnl]
        vpbroadcastb    zmm12, byte ptr [rip + .Lnib]
        vbroadcasti32x4 zmm11, [rip + .Lx_lut]  # key -> complement one-hot, '?' -> 0
        vbroadcasti32x4 zmm10, [rip + .Land_lut]        # key -> one-hot, '?' -> 0x3f (AND-fold)
        vmovdqa64       zmm16, [rip + .Llane]   # vpermb index: byte i <- byte i/8
        vmovdqa64       zmm14, [rip + .Llane8]  # vpermb index: byte i <- byte i/8 + 8
        vmovdqa64       zmm17, [rip + .Lofs1]   # byte i = i%8 + 1
        vmovdqa64       zmm13, [rip + .Lofs0]   # byte i = i%8
        vmovdqa64       zmm9, [rip + .Ltr8]     # vpermb index: 8x8 byte transpose per zmm
        vpternlogd      zmm19, zmm19, zmm19, 0xff
        vpbroadcastw    zmm18, word ptr [rip + .Lnine]
        vpsrlw          zmm31, zmm19, 15        # words of 1
        vpsrlw          zmm30, zmm19, 10        # words of 0x3f
        vpackuswb       zmm30, zmm30, zmm30     # bytes of 0x3f: a class with two colours
        xor     r12d, r12d                      # part 1

# Pass 1: table of line starts, ns[0] = 0, ns[i] = 1 + position of newline i-1, as
# words: per 64-byte block, compress the positions + 1 of its newlines (two
# vpcompressw into registers, then plain stores).
        vmovdqa64 zmm4, [rip + .Lwidx1]         # words 1..32
        vpbroadcastw zmm6, word ptr [rip + .Lw32]
        vpaddw  zmm5, zmm6, zmm4                # words 33..64
        vpaddw  zmm6, zmm6, zmm6                # 64
        mov     word ptr [r11], 0
        lea     rdx, [r11 + 2]                  # append pointer
        xor     ecx, ecx
.Lns:
        vpcmpeqb k1, zmm15, [r9 + rcx]
        kmovq   rax, k1
        kshiftrq k2, k1, 32
        vpcompressw zmm0{k1}{z}, zmm4
        vpcompressw zmm1{k2}{z}, zmm5
        mov     esi, eax
        shr     rax, 32
        popcnt  esi, esi
        popcnt  eax, eax
        vmovdqu16 [rdx], zmm0
        vmovdqu16 [rdx + 2*rsi], zmm1
        lea     rdx, [rdx + 2*rsi]
        lea     rdx, [rdx + 2*rax]
        vpaddw  zmm4, zmm4, zmm6
        vpaddw  zmm5, zmm5, zmm6
        add     rcx, 64
        cmp     rcx, r8
        jb      .Lns
        vpbroadcastw zmm0, word ptr [rdx - 2]   # pad: 96 empty lines past the last one
        vpaddw  zmm0, zmm0, [rip + .Lwidx1]
        vmovdqu16 [rdx], zmm0
        vpaddw  zmm0, zmm0, zmm6
        vmovdqu16 [rdx + 64], zmm0              # (+64: the pad keeps going up by 32 per
        vpaddw  zmm0, zmm0, zmm6                #  store, which is all that matters:
        vmovdqu16 [rdx + 128], zmm0             #  every padding line has length 0)
        sub     rdx, 2                          # ns + 2N: batches run while 64b < N

# Pass 2, one batch = 64 lines = eight steps of eight.  A step drops lines 8k..8k+7
# (which lie in the 128 bytes from ns[8k]) into the qword lanes of a zmm with one
# vpermi2b, appends them to the concatenation, and transposes the zmm 8x8 bytewise so
# that qword b holds character b of the eight lines.  After eight steps an 8x8 qword
# transpose leaves P_b = character b of all 64 lines, and the residue classes of all
# seven periods are a few ORs of whole registers.
        .macro  STEP y
        movzx   eax, word ptr [r11]             # s = start of line 8k
        vmovdqu xmm2, [r11]                     # starts
        vmovdqu xmm3, [r11 + 2]                 # next starts
        vpbroadcastw xmm1, word ptr [r11]
        vpsubw  xmm3, xmm3, xmm2                # L1_j = length + 1
        vpsubw  xmm2, xmm2, xmm1                # start_j - s
        vpackuswb xmm2, xmm2, xmm3              # bytes 0..7 starts, 8..15 L1
        vpermb  zmm1, zmm14, zmm2               # L1_j over lane j
        vpermb  zmm2, zmm16, zmm2               # start_j over lane j
        vpcmpub k3, zmm17, zmm1, 1              # byte b of lane j is real iff b + 1 < L1_j
        vpaddb  zmm2, zmm2, zmm13               # gather index: start_j + b
        vmovdqu8 zmm0, [r9 + rax]
        vpermi2b zmm2{k3}{z}, zmm0, [r9 + rax + 64]     # the lines, zero padded
        movzx   ecx, word ptr [r11 + 16]
        sub     ecx, eax                        # bytes of lines 8k..8k+7, newlines included
        vpsrlw  zmm3, zmm2, 1
        vpternlogd zmm3, zmm2, zmm12, 0x28      # key = (c ^ c>>1) & 15
        vpshufb zmm0, zmm11, zmm3               # complement one-hot, '?' and padding = 0
        vpshufb zmm5, zmm10, zmm3               # one-hot, '?' = 0x3f
        vpcompressb zmm5{k3}{z}, zmm5
        vmovdqu8 [r10], zmm5                    # append to the concatenation
        lea     r10, [r10 + rcx - 8]
        add     r11, 16
        vpermb  \y, zmm9, zmm0                  # qword b = character b of the 8 lines
        .endm

.Lbatch:
        vmovdqu16 zmm0, [r11 + 2]               # L1 = ns[i+1] - ns[i] for the 64 lines
        vpsubw  zmm0, zmm0, [r11]
        vmovdqu16 zmm1, [r11 + 66]
        vpsubw  zmm1, zmm1, [r11 + 64]
        vpcmpuw k1, zmm0, zmm18, 6              # a line longer than 8: slow path
        vpcmpuw k2, zmm1, zmm18, 6
        kortestd k1, k2
        jnz     .Lbail
        vpcmpuw k1, zmm0, zmm31, 6              # lines to count: not blank (L1 > 1)
        vpcmpuw k2, zmm1, zmm31, 6
        kunpckdq k1, k2, k1
        kmovq   rbx, k1

        STEP    zmm20
        STEP    zmm21
        STEP    zmm22
        STEP    zmm23
        STEP    zmm24
        STEP    zmm25
        STEP    zmm26
        STEP    zmm27

        vpunpcklqdq zmm0, zmm20, zmm21          # 8x8 qword transpose, three rounds
        vpunpckhqdq zmm1, zmm20, zmm21
        vpunpcklqdq zmm2, zmm22, zmm23
        vpunpckhqdq zmm3, zmm22, zmm23
        vpunpcklqdq zmm4, zmm24, zmm25
        vpunpckhqdq zmm5, zmm24, zmm25
        vpunpcklqdq zmm6, zmm26, zmm27
        vpunpckhqdq zmm7, zmm26, zmm27
        vshufi64x2 zmm20, zmm0, zmm2, 0x88
        vshufi64x2 zmm22, zmm0, zmm2, 0xdd
        vshufi64x2 zmm21, zmm1, zmm3, 0x88
        vshufi64x2 zmm23, zmm1, zmm3, 0xdd
        vshufi64x2 zmm24, zmm4, zmm6, 0x88
        vshufi64x2 zmm26, zmm4, zmm6, 0xdd
        vshufi64x2 zmm25, zmm5, zmm7, 0x88
        vshufi64x2 zmm27, zmm5, zmm7, 0xdd
        vshufi64x2 zmm0, zmm20, zmm24, 0x88     # P0
        vshufi64x2 zmm4, zmm20, zmm24, 0xdd     # P4
        vshufi64x2 zmm1, zmm21, zmm25, 0x88     # P1
        vshufi64x2 zmm5, zmm21, zmm25, 0xdd     # P5
        vshufi64x2 zmm2, zmm22, zmm26, 0x88     # P2
        vshufi64x2 zmm6, zmm22, zmm26, 0xdd     # P6
        vshufi64x2 zmm3, zmm23, zmm27, 0x88     # P3
        vshufi64x2 zmm7, zmm23, zmm27, 0xdd     # P7

        # residue classes (OR of complement one-hots): a class holds two colours iff
        # its OR is 0x3f.  One compare per class gives a 64-line mask.
        vporq   zmm20, zmm0, zmm7               # p = 7: {0,7}
        vpcmpeqb k7, zmm20, zmm30
        vporq   zmm20, zmm0, zmm6               # p = 6: {0,6} {1,7}
        vporq   zmm21, zmm1, zmm7
        vpcmpeqb k6, zmm20, zmm30
        vpcmpeqb k1, zmm21, zmm30
        korq    k6, k6, k1
        vporq   zmm20, zmm0, zmm5               # p = 5: {0,5} {1,6} {2,7}
        vporq   zmm21, zmm1, zmm6
        vporq   zmm22, zmm2, zmm7
        vpcmpeqb k5, zmm20, zmm30
        vpcmpeqb k1, zmm21, zmm30
        vpcmpeqb k2, zmm22, zmm30
        korq    k5, k5, k1
        korq    k5, k5, k2
        vporq   zmm20, zmm0, zmm4               # p = 4: {0,4} {1,5} {2,6} {3,7}
        vporq   zmm21, zmm1, zmm5
        vporq   zmm22, zmm2, zmm6
        vporq   zmm23, zmm3, zmm7
        vpcmpeqb k4, zmm20, zmm30
        vpcmpeqb k1, zmm21, zmm30
        vpcmpeqb k2, zmm22, zmm30
        vpcmpeqb k3, zmm23, zmm30
        korq    k4, k4, k1
        korq    k2, k2, k3
        korq    k4, k4, k2
        vporq   zmm20, zmm20, zmm22             # p = 2: {0,2,4,6} {1,3,5,7}
        vporq   zmm21, zmm21, zmm23
        vpcmpeqb k2, zmm20, zmm30
        vpcmpeqb k1, zmm21, zmm30
        korq    k2, k2, k1
        vporq   zmm20, zmm20, zmm21             # p = 1: everything
        vpcmpeqb k1, zmm20, zmm30
        vpternlogq zmm0, zmm3, zmm6, 0xfe       # p = 3: {0,3,6} {1,4,7} {2,5}
        vpternlogq zmm1, zmm4, zmm7, 0xfe
        vporq   zmm2, zmm2, zmm5
        vpcmpeqb k3, zmm0, zmm30
        vpcmpeqb k0, zmm1, zmm30
        korq    k3, k3, k0
        vpcmpeqb k0, zmm2, zmm30
        korq    k3, k3, k0

        # cost = 1 + #{q : no p <= q fits}: sum popcounts of the running AND of fails
        popcnt  rax, rbx
        kmovq   rcx, k1
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k2
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k3
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k4
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k5
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k6
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        kmovq   rcx, k7
        and     rbx, rcx
        popcnt  rcx, rbx
        add     rax, rcx
        add     r12, rax
        cmp     r11, rdx
        jb      .Lbatch

        vpbroadcastb zmm0, byte ptr [rip + .Lqmark3f]   # pad the concatenation with '?'
        vmovdqu8 [r10], zmm0
        vmovdqu8 [r10 + 64], zmm0
        mov     rsi, [rsp + 8]
        mov     [rsi], r12

        # part 2: smallest period of the concatenation (AND encoding: '?' = 0x3f, so a
        # residue class is consistent iff the AND of its bytes is nonzero)
        mov     rdi, [rsp + 16]
        add     rdi, [rdi + 16]                 # cat
        mov     r8, r10
        sub     r8, rdi                         # n
        vmovdqu8 zmm0, [rdi]                    # A = the first 64 bytes
        vpcmpneqb k2, zmm0, [rip + .Lqm64]      # A's readable bytes
        mov     eax, 1                          # p
        lea     r11, [r8 - 3]                   # last p of an unrolled quad
.Lpf4:                                          # prefilter: S[i] vs S[i+p], i < 32 (ymm: on
        cmp     rax, r11                        # Zen 4 a zmm test costs two of these)
        jge     .Lpf1
        vptestnmb k1{k2}, ymm0, [rdi + rax]     # readable A[i], different colour at i+p
        kortestd k1, k1
        jz      .Lpf_hit0
        vptestnmb k1{k2}, ymm0, [rdi + rax + 1]
        kortestd k1, k1
        jz      .Lpf_hit1
        vptestnmb k1{k2}, ymm0, [rdi + rax + 2]
        kortestd k1, k1
        jz      .Lpf_hit2
        vptestnmb k1{k2}, ymm0, [rdi + rax + 3]
        kortestd k1, k1
        jz      .Lpf_hit3
        add     rax, 4
        jmp     .Lpf4
.Lpf_hit3:
        inc     rax
.Lpf_hit2:
        inc     rax
.Lpf_hit1:
        inc     rax
.Lpf_hit0:                                      # survivor: try i < 64, then the full check
        vptestnmb k1{k2}, zmm0, [rdi + rax]
        kortestq k1, k1
        jnz     .Lpf_next
        call    .Lfold
        jnc     .Lp2_done
.Lpf_next:
        inc     rax
        jmp     .Lpf4
.Lpf1:
        cmp     rax, r8
        jae     .Lp2_full
        vptestnmb k1{k2}, zmm0, [rdi + rax]
        kortestq k1, k1
        jnz     .Lpf1_next
        call    .Lfold
        jnc     .Lp2_done
.Lpf1_next:
        inc     rax
        jmp     .Lpf1
.Lp2_full:
        mov     rax, r8                         # p = n always fits (0 for an empty string)
.Lp2_done:
        mov     rdx, [rsp]
        mov     [rdx], rax

        add     rsp, 24
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        vzeroupper
        xor     eax, eax
        ret

.Lbail:                                         # a long line: redo everything on the slow path
        pop     rdx
        pop     rsi
        pop     rdi
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        vzeroupper
        jmp     .Lslow_solve
        .size   day04_solve, .-day04_solve


        .type   .Lfold, @function
# Full check of period p = rax on the n = r8 bytes at rdi (AND encoding, >= 64 bytes of
# 0x3f after them): AND-fold each 64-column block of rows of width p, a zero byte in
# a real column is a conflict.  CF = 1 if p fails.  Clobbers rcx, rdx, r9, zmm1, k1.
.Lfold:
        xor     ecx, ecx                        # column block j
.Lf_col:
        vpternlogd zmm1, zmm1, zmm1, 0xff
        lea     rdx, [rdi + rcx]
        lea     r9, [rdi + r8]
.Lf_row:
        vpandq  zmm1, zmm1, [rdx]
        add     rdx, rax
        cmp     rdx, r9
        jb      .Lf_row
        mov     rdx, rax
        sub     rdx, rcx                        # columns left in this block
        bzhi    r9, r14, rdx                    # (bzhi reads only the low 8 bits of the
        cmp     rdx, 64                         #  index, so clamp: >= 64 keeps all 64)
        cmovae  r9, r14
        kmovq   k1, r9
        vptestnmb k1{k1}, zmm1, zmm1
        kortestq k1, k1
        jnz     .Lf_fail
        add     rcx, 64
        cmp     rcx, rax
        jb      .Lf_col
        clc
        ret
.Lf_fail:
        stc
        ret
        .size   .Lfold, .-.Lfold


        .type   .Lslow_solve, @function
# The AVX2 path: same signature as day04_solve, used when a line is longer than 8.
.Lslow_solve:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        push    rdi                             # [rsp+16] handle
        push    rsi                             # [rsp+8]  part1 out
        push    rdx                             # [rsp]    part2 out

        mov     r8, [rdi]                       # n
        lea     r9, [rdi + 64]                  # data (32-byte aligned)
        mov     r10, [rdi + 16]
        add     r10, rdi                        # cat: append pointer
        xor     r11d, r11d                      # part 1: long lines, minus padding lanes
        mov     r12d, 4                         # free lanes in the queue ymm3
        mov     rbx, r9                         # start of the current line
        xor     ecx, ecx                        # block offset into data

        vpbroadcastb    ymm15, byte ptr [rip + .Lnl]
        vpbroadcastb    ymm14, byte ptr [rip + .Lqmark]
        vmovdqa         ymm13, [rip + .Lidx]
        vpbroadcastb    ymm12, byte ptr [rip + .Lnib]
        vbroadcasti128  ymm11, [rip + .Lbit_lut]
        vpbroadcastb    ymm10, byte ptr [rip + .Lhi]
        vpbroadcastb    ymm9, byte ptr [rip + .Lone]
        vpxor           ymm8, ymm8, ymm8        # sum of the four lanes' costs
        vpxor           ymm6, ymm6, ymm6
        vpxor           ymm3, ymm3, ymm3        # queue: one line (junk zeroed) per qword lane

.Lblock:
        vmovdqa ymm0, [r9 + rcx]
        vpcmpeqb ymm0, ymm0, ymm15
        vpmovmskb edx, ymm0                     # newline positions in this block
        test    edx, edx
        jz      .Lnext_block
.Lline:
        tzcnt   eax, edx
        blsr    edx, edx
        add     rax, rcx
        add     rax, r9                         # address of the '\n'
        mov     rsi, rax
        sub     rsi, rbx                        # line length
        lea     rdi, [rax + 1]                  # next line start, assigned at .Lline_done
        test    rsi, rsi
        jz      .Lline_done                     # blank line
        cmp     rsi, 8
        ja      .Llong

        mov     rax, [rbx]                      # the line (plus junk past its end)
        mov     [r10], rax                      # append to the concatenation
        add     r10, rsi
        lea     r13d, [rsi*8]
        bzhi    rax, rax, r13                   # zero the bytes past the end
        vmovq   xmm0, rax
        vpermq  ymm3, ymm3, 0x93                # rotate the queue up one lane
        vpblendd ymm3, ymm3, ymm0, 0x03         # and drop the line into lane 0
        dec     r12d
        jnz     .Lline_done
        call    .Lgroup                         # queue full: fold four lines
        mov     r12d, 4
.Lline_done:
        mov     rbx, rdi
        test    edx, edx
        jnz     .Lline
.Lnext_block:
        add     rcx, 32
        cmp     rcx, r8
        jb      .Lblock

        sub     r11, r12                        # flush the queue: pad with empty lines, which
.Lpad:                                          # cost 1 each (all '?'), hence the subtraction
        vpermq  ymm3, ymm3, 0x93
        vpblendd ymm3, ymm3, ymm6, 0x03
        dec     r12d
        jnz     .Lpad
        call    .Lgroup

        mov     rdi, [rsp + 16]                 # part 2: period of the concatenation
        add     rdi, [rdi + 16]
        mov     rsi, r10
        sub     rsi, rdi
        call    .Lperiod
        mov     rdx, [rsp]
        mov     [rdx], rax

        vextracti128 xmm0, ymm8, 1              # part 1 = sum of lanes + long lines - padding
        vpaddq  xmm0, xmm0, xmm8
        vpshufd xmm1, xmm0, 0xee
        vpaddq  xmm0, xmm0, xmm1
        vmovq   rax, xmm0
        add     rax, r11
        mov     rsi, [rsp + 8]
        mov     [rsi], rax

        add     rsp, 24
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        vzeroupper
        xor     eax, eax
        ret

.Llong:                                         # line longer than a qword: copy, then general routine
        push    rcx
        push    rdx
        push    rdi
        xor     eax, eax
.Lcopy:
        movzx   r13d, byte ptr [rbx + rax]
        mov     [r10 + rax], r13b
        inc     rax
        cmp     rax, rsi
        jb      .Lcopy
        add     r10, rsi
        mov     rdi, rbx
        call    .Lperiod
        add     r11, rax
        pop     rdi
        pop     rdx
        pop     rcx
        jmp     .Lline_done
        .size   .Lslow_solve, .-.Lslow_solve


        .type   .Lgroup, @function
# Fold the four queued lines in ymm3 (raw bytes, zero past each line's end) and add
# their costs to ymm8.  Clobbers ymm0-2, ymm7.
.Lgroup:
        vpsrlw  ymm1, ymm3, 1
        vpxor   ymm1, ymm1, ymm3
        vpand   ymm1, ymm1, ymm12               # key = (c ^ c>>1) & 15
        vpshufb ymm0, ymm11, ymm1               # W: 1 << colour, 0 for '?' and padding
        vmovdqa ymm7, [rip + .Lq8]              # cost = 8 unless a smaller p fits
        vpsrlq  ymm1, ymm0, 56                  # p = 7..4: one shift each
        vpor    ymm1, ymm1, ymm0
        PASSV   7
        vpsrlq  ymm1, ymm0, 48
        vpor    ymm1, ymm1, ymm0
        PASSV   6
        vpsrlq  ymm1, ymm0, 40
        vpor    ymm1, ymm1, ymm0
        PASSV   5
        vpsrlq  ymm1, ymm0, 32
        vpor    ymm1, ymm1, ymm0
        PASSV   4
        vpsrlq  ymm1, ymm0, 24                  # p = 3: shifts 24, 48
        vpsrlq  ymm2, ymm0, 48
        vpor    ymm1, ymm1, ymm0
        vpor    ymm1, ymm1, ymm2
        PASSV   3
        vpsrlq  ymm1, ymm0, 16                  # p = 2: shifts 16, 32, 48
        vpor    ymm1, ymm1, ymm0
        vpsrlq  ymm2, ymm1, 32
        vpor    ymm1, ymm1, ymm2
        PASSV   2
        vpsrlq  ymm1, ymm0, 8                   # p = 1: OR of all bytes
        vpor    ymm1, ymm1, ymm0
        vpsrlq  ymm2, ymm1, 16
        vpor    ymm1, ymm1, ymm2
        vpsrlq  ymm2, ymm1, 32
        vpor    ymm1, ymm1, ymm2
        PASSV   1                               # smallest p wins: blended last
        vpaddq  ymm8, ymm8, ymm7
        ret
        .size   .Lgroup, .-.Lgroup


        .type   .Lperiod, @function
# rax = smallest period of the n (rsi) bytes at rdi; the 32 bytes after them must
# be readable.  Clobbers rax, rcx, rdx, r13-r15, ymm0-2, ymm4; uses ymm14 ('?'), ymm13 (0..31).
.Lperiod:
        mov     r13d, 1                         # p
.Lp_next:
        cmp     r13, rsi
        jae     .Lp_full                        # p >= n: n always fits
        mov     r14, r13                        # s = k*p, k = 1
.Lp_shift:
        mov     r15, rsi
        sub     r15, r14                        # bytes to compare: n - s (> 0)
        lea     rdx, [rdi + r14]                # S + s
        xor     eax, eax                        # i
.Lp_vec:
        cmp     r15, 32
        jb      .Lp_tail
        vmovdqu ymm0, [rdi + rax]
        vmovdqu ymm1, [rdx + rax]
        vpcmpeqb ymm2, ymm0, ymm1
        vpcmpeqb ymm0, ymm0, ymm14
        vpcmpeqb ymm1, ymm1, ymm14
        vpor    ymm2, ymm2, ymm0
        vpor    ymm2, ymm2, ymm1                # lane ok iff equal or either is '?'
        vpmovmskb ecx, ymm2
        cmp     ecx, -1
        jne     .Lp_fail
        add     rax, 32
        sub     r15, 32
        jmp     .Lp_vec
.Lp_tail:
        test    r15, r15
        jz      .Lp_shift_ok
        vmovdqu ymm0, [rdi + rax]
        vmovdqu ymm1, [rdx + rax]
        vpcmpeqb ymm2, ymm0, ymm1
        vpcmpeqb ymm0, ymm0, ymm14
        vpcmpeqb ymm1, ymm1, ymm14
        vpor    ymm2, ymm2, ymm0
        vpor    ymm2, ymm2, ymm1
        vmovd   xmm4, r15d
        vpbroadcastb ymm4, xmm4
        vpcmpgtb ymm4, ymm4, ymm13              # lane valid iff idx < remaining
        vpandn  ymm2, ymm2, ymm4                # conflicts = ~ok & valid
        vptest  ymm2, ymm2
        jnz     .Lp_fail
.Lp_shift_ok:
        add     r14, r13                        # next multiple of p
        cmp     r14, rsi
        jb      .Lp_shift
        mov     rax, r13
        ret
.Lp_fail:
        inc     r13
        jmp     .Lp_next
.Lp_full:
        mov     rax, rsi
        ret
        .size   .Lperiod, .-.Lperiod


        .globl  day04_free
        .type   day04_free, @function
# void day04_free(void *h)
day04_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + 8]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day04_free, .-day04_free


        .section .rodata
        .p2align 5
.Lq1:   .quad   1, 1, 1, 1                      # cost candidates, broadcast per lane
        .quad   2, 2, 2, 2
        .quad   3, 3, 3, 3
        .quad   4, 4, 4, 4
        .quad   5, 5, 5, 5
        .quad   6, 6, 6, 6
        .quad   7, 7, 7, 7
.Lq8:   .quad   8, 8, 8, 8
.Lidx:
        .byte   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .byte   16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
# key -> 1 << colour:  r(0xb)=1 o(8)=2 y(5)=4 g(4)=8 b(3)=16 v(0xd)=32, '?'(0) and '\n'(0xf) -> 0
.Lbit_lut:
        .byte   0, 0, 0, 0x10, 0x08, 0x04, 0, 0, 0x02, 0, 0, 0x01, 0, 0x20, 0, 0
.Lnib:
        .byte   0x0f
.Lhi:
        .byte   0x80
.Lone:
        .byte   0x01
.Lnl:
        .byte   0x0a                            # '\n'
.Lqmark:
        .byte   0x3f                            # '?'
.Lnine:
        .word   9
.Lw32:
        .word   32
.Lw64:
        .word   64
.Lqmark3f:
        .byte   0x3f                            # '?' in the AND encoding
# key -> complement one-hot (0x3f ^ 1 << colour), '?' and padding (key 0) -> 0
.Lx_lut:
        .byte   0, 0, 0, 0x2f, 0x37, 0x3b, 0, 0, 0x3d, 0, 0, 0x3e, 0, 0x1f, 0, 0
# key -> AND encoding: colours one-hot as above, '?' and padding (key 0) -> 0x3f
.Land_lut:
        .byte   0x3f, 0x3f, 0x3f, 0x10, 0x08, 0x04, 0x3f, 0x3f, 0x02, 0x3f, 0x3f, 0x01, 0x3f, 0x20, 0x3f, 0x3f
        .p2align 6
.Llane:
        .byte   0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
        .byte   2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
        .byte   4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5
        .byte   6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7
.Llane8:
        .byte   8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9
        .byte   10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11
        .byte   12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13
        .byte   14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15
.Lwidx1:
        .word   1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
        .word   17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
.Ltr8:                                          # byte 8b+j <- byte 8j+b
        .irp    b, 0, 1, 2, 3, 4, 5, 6, 7
        .byte   \b, \b+8, \b+16, \b+24, \b+32, \b+40, \b+48, \b+56
        .endr
.Lofs0:
        .rept   8
        .byte   0, 1, 2, 3, 4, 5, 6, 7
        .endr
.Lofs1:
        .rept   8
        .byte   1, 2, 3, 4, 5, 6, 7, 8
        .endr
.Lqm64:
        .fill   64, 1, 0x3f

        .section .note.GNU-stack,"",@progbits
