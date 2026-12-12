# day02.S -- AoC 2026 day 2 "Fulminating Farmland", x86-64 AVX-512 (BW/VBMI), no libc.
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
# and the last byte, 64 bytes per iteration: the previous byte's idx comes from one
# vpermt2b of [previous chunk | this chunk], vpcmpgtb writes a mask and a masked vpaddb
# counts per byte (vpsadbw sums at the end).  Byte -> nibble key is (c ^ (c>>1)) & 15
# (one vpternlogd), collision free for roygbv
# and 0 for the zero padding after the data (which therefore never counts as "greater"
# and contributes no presence bit, so no tail masking is needed).
#
# Handle layout (one anonymous mmap, page aligned):
#   [0]  n            qword, bytes of program after stripping trailing whitespace
#   [8]  maplen       qword
#   [64] data         n bytes, followed by >= 64 zero bytes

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

        lea     r13, [r12 + 64 + 64 + 4095]     # header + padding, page rounded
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

        vpbroadcastb    zmm7, byte ptr [rip + .Lnib]
        vbroadcasti32x4 zmm6, [rip + .Lidx_lut]
        vbroadcasti32x4 zmm5, [rip + .Lbit_lut]
        vmovdqa64       zmm8, [rip + .Lprev_idx]        # vpermi2b: byte i <- byte 63 + i
        vpbroadcastb    zmm9, byte ptr [rip + .Lone]
        vpxord  zmm4, zmm4, zmm4                # previous chunk's idx (byte 63 = idx 'r' = 0)
        vpxord  zmm3, zmm3, zmm3                # OR of presence bits
        vpxord  zmm12, zmm12, zmm12             # qword sums of the counts below
        vpxord  zmm13, zmm13, zmm13
        xor     ecx, ecx                        # offset
.Lblock:                                        # at most 255 iterations per block, so the
        lea     r10, [rcx + 255 * 64]           # byte counters cannot overflow
        cmp     r10, r8
        cmova   r10, r8
        vpxord  zmm10, zmm10, zmm10             # per-byte count of cur > prev
.Lloop:
        vmovdqa64 zmm0, [r9 + rcx]              # 64 raw bytes
        vpsrlw  zmm1, zmm0, 1
        vpternlogd zmm1, zmm0, zmm7, 0x28       # key = (c ^ c>>1) & 15
        vpshufb zmm2, zmm6, zmm1                # idx 0..5
        vpshufb zmm1, zmm5, zmm1                # 1 << idx
        vpord   zmm3, zmm3, zmm1
        vpermt2b zmm4, zmm8, zmm2               # [prev.63 | cur.0..62]: the previous byte's idx
        vpcmpgtb k1, zmm2, zmm4                 # cur > prev
        vpaddb  zmm10{k1}, zmm10, zmm9
        vmovdqa64 zmm4, zmm2
        add     rcx, 64
        cmp     rcx, r10
        jb      .Lloop
        vpsadbw zmm10, zmm10, zmm13
        vpaddq  zmm12, zmm12, zmm10             # eight qword sums
        cmp     rcx, r8
        jb      .Lblock
        vmovdqa64 zmm10, zmm12
        vextracti64x4 ymm11, zmm10, 1
        vpaddq  ymm10, ymm10, ymm11
        vextracti128 xmm11, ymm10, 1
        vpaddq  xmm10, xmm10, xmm11
        vpshufd xmm11, xmm10, 0xee
        vpaddq  xmm10, xmm10, xmm11
        vmovq   rax, xmm10                      # count of cur > prev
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
        vextracti64x4 ymm0, zmm3, 1
        vpor    ymm3, ymm3, ymm0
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
.Lone:
        .byte   1
        .p2align 6
.Lprev_idx:                                     # byte i <- byte 63 + i of [prev | cur]
        .byte   63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78
        .byte   79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94
        .byte   95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110
        .byte   111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126

        .section .note.GNU-stack,"",@progbits
