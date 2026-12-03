# day02.S -- AoC 2026 day 2 "Fulminating Farmland", x86-64 AVX2, no libc.
#
# Exports the aoc.h contract: day02_load / day02_solve / day02_free.
#
# Math, with colours mapped to idx r=0 o=1 y=2 g=3 b=4 v=5:
#   part1 = idx[n-1] + 6 * #{ i : idx[i] <= idx[i-1] }        (idx[-1] = 0, the start)
#           because the per-step distance ((cur - prev - 1) mod 6) + 1 telescopes to
#           idx[n-1] plus 6 for every non-increasing step.
#   part2 = 6n - 6 + min{ idx present, idx != 0 }   (or 6n if only r's)
#           the greedy always stays on its colour (6 each) and otherwise steps to the
#           next lower colour cyclically, so transition costs telescope too.
#
# So one SIMD pass needs: count of (cur > prev) bytes, OR of per-colour presence bits,
# and the last byte.  Byte -> nibble key is (c ^ (c>>1)) & 15, collision free for roygbv
# and 0 for the zero padding after the data (which therefore never counts as "greater"
# and contributes no presence bit, so no tail masking is needed).
#
# Handle layout (one anonymous mmap, page aligned):
#   [0]  n            qword, bytes of program after stripping trailing whitespace
#   [8]  maplen       qword
#   [64] data         n bytes, followed by >= 32 zero bytes

        .intel_syntax noprefix
        .text

        .globl  day02_load
        .type   day02_load, @function
# void *day02_load(const char *path)
day02_load:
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

        lea     r13, [r12 + 64 + 32 + 4095]     # header + padding, page rounded
        and     r13, -4096
        mov     eax, 9                          # mmap(0, len, RW, PRIVATE|ANON, -1, 0)
        xor     edi, edi
        mov     rsi, r13
        mov     edx, 3
        mov     r10d, 0x22
        mov     r8, -1
        xor     r9d, r9d
        syscall
        cmp     rax, -4095
        jae     .Lfail_close
        mov     r14, rax                        # buf

        xor     r15d, r15d                      # bytes read so far
.Lread:
        cmp     r15, r12
        jae     .Lread_done
        xor     eax, eax                        # read(fd, buf+64+got, size-got)
        mov     edi, ebx
        lea     rsi, [r14 + 64 + r15]
        mov     rdx, r12
        sub     rdx, r15
        syscall
        test    rax, rax
        jle     .Lread_done
        add     r15, rax
        jmp     .Lread
.Lread_done:
        mov     eax, 3                          # close(fd)
        mov     edi, ebx
        syscall

.Lstrip:                                        # drop trailing newline/whitespace, zero it
        test    r15, r15
        jz      .Lstrip_done
        movzx   eax, byte ptr [r14 + 64 + r15 - 1]
        cmp     al, 'a'
        jae     .Lstrip_done
        mov     byte ptr [r14 + 64 + r15 - 1], 0
        dec     r15
        jmp     .Lstrip
.Lstrip_done:
        mov     [r14], r15
        mov     [r14 + 8], r13
        mov     rax, r14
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
        .size   day02_load, .-day02_load


        .globl  day02_solve
        .type   day02_solve, @function
# int day02_solve(void *h, int64_t *part1, int64_t *part2)
day02_solve:
        mov     r8, [rdi]                       # n
        lea     r9, [rdi + 64]                  # data (32-byte aligned)

        vpbroadcastb    ymm7, byte ptr [rip + .Lnib]
        vbroadcasti128  ymm6, [rip + .Lidx_lut]
        vbroadcasti128  ymm5, [rip + .Lbit_lut]
        vpxor   ymm4, ymm4, ymm4                # previous chunk's idx (lane hi byte 31 = idx 'r' = 0)
        vpxor   ymm3, ymm3, ymm3                # OR of presence bits
        xor     eax, eax                        # count of cur > prev
        xor     ecx, ecx                        # offset

.Lloop:
        vmovdqa ymm0, [r9 + rcx]                # 32 raw bytes
        vpsrlw  ymm1, ymm0, 1
        vpxor   ymm1, ymm1, ymm0
        vpand   ymm1, ymm1, ymm7                # key = (c ^ c>>1) & 15
        vpshufb ymm2, ymm6, ymm1                # idx 0..5
        vpshufb ymm1, ymm5, ymm1                # 1 << idx
        vpor    ymm3, ymm3, ymm1
        vperm2i128 ymm1, ymm4, ymm2, 0x21       # [prev.hi | cur.lo]
        vpalignr ymm1, ymm2, ymm1, 15           # idx shifted right one byte = prev
        vmovdqa ymm4, ymm2
        vpcmpgtb ymm1, ymm2, ymm1               # cur > prev
        vpmovmskb r10d, ymm1
        popcnt  r10d, r10d
        add     eax, r10d
        add     rcx, 32
        cmp     rcx, r8
        jb      .Lloop

        # part1 = idx[n-1] + 6 * (n - greater)
        mov     rcx, r8
        sub     rcx, rax                        # not-greater count
        lea     rcx, [rcx + rcx*2]
        add     rcx, rcx                        # * 6
        movzx   eax, byte ptr [r9 + r8 - 1]
        mov     r10d, eax
        shr     r10d, 1
        xor     eax, r10d
        and     eax, 15
        lea     r10, [rip + .Lidx_lut]
        movzx   eax, byte ptr [r10 + rax]
        add     rax, rcx
        mov     [rsi], rax

        # part2 = 6n - 6 + tzcnt((present & 0x3e) | 0x40)
        vextracti128 xmm0, ymm3, 1
        vpor    xmm0, xmm0, xmm3
        vpshufd xmm1, xmm0, 0xee
        vpor    xmm0, xmm0, xmm1
        vmovq   rax, xmm0
        mov     rcx, rax
        shr     rcx, 32
        or      eax, ecx
        mov     ecx, eax
        shr     ecx, 16
        or      eax, ecx
        mov     ecx, eax
        shr     ecx, 8
        or      eax, ecx
        and     eax, 0x3e
        or      eax, 0x40
        tzcnt   eax, eax
        lea     rcx, [r8 + r8*2]
        lea     rax, [rax + rcx*2 - 6]
        mov     [rdx], rax

        vzeroupper
        xor     eax, eax
        ret
        .size   day02_solve, .-day02_solve


        .globl  day02_free
        .type   day02_free, @function
# void day02_free(void *h)
day02_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + 8]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day02_free, .-day02_free


        .section .rodata
        .p2align 4
# key -> idx:  r(0xb)=0 o(8)=1 y(5)=2 g(4)=3 b(3)=4 v(0xd)=5, everything else 0
.Lidx_lut:
        .byte   0, 0, 0, 4, 3, 2, 0, 0, 1, 0, 0, 0, 0, 5, 0, 0
# key -> 1 << idx
.Lbit_lut:
        .byte   0, 0, 0, 0x10, 0x08, 0x04, 0, 0, 0x02, 0, 0, 0x01, 0, 0x20, 0, 0
.Lnib:
        .byte   0x0f

        .section .note.GNU-stack,"",@progbits
