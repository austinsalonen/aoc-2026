# day04.S -- AoC 2026 day 4 "Perilous Pier", x86-64 AVX2 + BMI1/BMI2, no libc.
#
# Exports the aoc.h contract: day04_load / day04_solve / day04_free.
#
# A barcode can be printed with p instructions iff every pair of known colours at
# positions i == j (mod p) agree ('?' is compatible with everything, but it does
# not make compatibility transitive, so neighbours alone are not enough).  The
# cost of a barcode is its smallest such p; p = length always works.
#
# Part 1 (every line of the input is at most 8 bytes, so a line fits a qword):
#   lines are gathered four at a time into the qword lanes of a ymm (the bytes
#   past each end zeroed with bzhi), then mapped to one-hot colour bits (r=1 o=2 y=4
#   g=8 b=16 v=32, '?' -> 0) via the day 2 nibble key (c ^ c>>1) & 15 and a pshufb
#   table.  For period p the residue classes are OR-folded with qword shifts,
#       F = W | W>>8p | W>>16p | ...
#   and p fits iff no byte of F has two bits set:  ((F | 0x80..) - 0x01..) & F == 0
#   (the 0x80 keeps the byte subtraction from borrowing).  The candidates p = 7..1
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
#   [64] data         n bytes, followed by >= 32 zero bytes
#   [catoff] cat      room for n bytes + 64 of slack (part 2 reads past the end)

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

        lea     r13, [r12 + 1 + 32 + 63]        # data room: size + '\n' + 32 pad, 64 rounded
        and     r13, -64
        add     r13, 64                         # catoff = header + data room
        lea     r14, [r13 + r12 + 64 + 4095]    # + cat room, page rounded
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
day04_solve:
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
        .size   day04_solve, .-day04_solve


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

        .section .note.GNU-stack,"",@progbits
