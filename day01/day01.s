# AoC 2026 Day 1 "Dusty Shed" -- x86-64 AVX2, GNU as (Intel syntax)
#
#   void solve(const char *buf, size_t len, uint64_t out[2]);
#
# Input assumption: every line is exactly "ddd\n" (3-digit ID + newline), so the
# file is a fixed 4-byte stride.  buf needs >= 64 writable bytes of slack after
# buf+len (padding is stored there).
#
# Pipeline
#   1. zero a 1024 x u16 histogram
#   2. parse 16 IDs per iteration: two 32-byte loads, bytes-'0', pmaddubsw
#      [100,10,1,0] -> pmaddwd [1,1] -> 8 dwords each, packusdw -> 16 words,
#      pull them into GPRs with movq/pextrq + shifts, inc hist[id]
#      (the scatter is bound by the store-buffer commit rate, 1 line/cycle)
#   3. one pass over the histogram building 16-bit keys
#         key = min(count,63) << 10 | id
#      keeping per lane the 3 largest keys and, on key-1024 (so count==0 wraps
#      to 0xFC00|id and is never the smallest), the 3 smallest keys
#   4. fold 16 lanes -> 1 with the same insert network
#   5. if the largest count saturated at 63, redo 3+4 with exact 32-bit keys
#   6. ids are the low bits of the surviving keys; multiply

        .intel_syntax noprefix

        .section .rodata
        .p2align 5
c_ascii0:   .fill 32, 1, 0x30
c_mul:      .rept 8
            .byte 100, 10, 1, 0
            .endr
c_ones16:   .fill 16, 2, 1
c_idx16:    .short 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
c_16w:      .fill 16, 2, 16
c_63w:      .fill 16, 2, 63
c_1024w:    .fill 16, 2, 1024
c_minadj:   .fill 8, 4, 0xFFFF0000

        .bss
        .p2align 6
hist:       .skip 2048

        .text

# insert \x into the descending triple (\a,\b,\c); \t,\u scratch
        .macro INS_MAX op_min, op_max, a, b, c, x, t, u
        \op_min \t, \a, \x
        \op_max \a, \a, \x
        \op_min \u, \b, \t
        \op_max \b, \b, \t
        \op_max \c, \c, \u
        .endm
# insert \x into the ascending triple (\a,\b,\c)
        .macro INS_MIN op_min, op_max, a, b, c, x, t, u
        \op_max \t, \a, \x
        \op_min \a, \a, \x
        \op_max \u, \b, \t
        \op_min \b, \b, \t
        \op_min \c, \c, \u
        .endm
# one fold step: \perm is the shuffle that brings the other half into place
        .macro FOLD op_min, op_max, perm, imm, a, b, c, n1, n2, n3
        \perm   ymm0, \a, \imm
        \perm   ymm1, \b, \imm
        \perm   ymm2, \c, \imm
        INS_MAX \op_min, \op_max, \a, \b, \c, ymm0, ymm12, ymm13
        INS_MAX \op_min, \op_max, \a, \b, \c, ymm1, ymm12, ymm13
        INS_MAX \op_min, \op_max, \a, \b, \c, ymm2, ymm12, ymm13
        \perm   ymm0, \n1, \imm
        \perm   ymm1, \n2, \imm
        \perm   ymm2, \n3, \imm
        INS_MIN \op_min, \op_max, \n1, \n2, \n3, ymm0, ymm12, ymm13
        INS_MIN \op_min, \op_max, \n1, \n2, \n3, ymm1, ymm12, ymm13
        INS_MIN \op_min, \op_max, \n1, \n2, \n3, ymm2, ymm12, ymm13
        .endm
        .macro VPERMHALVES dst, src, imm
        vperm2i128 \dst, \src, \src, \imm
        .endm

# pull 4 word ids out of rax and bump their counters
        .macro SCATTER4
        movzx   ecx, ax
        mov     edx, eax
        shr     edx, 16
        rorx    r10, rax, 32
        movzx   r10d, r10w
        shr     rax, 48
        inc     word ptr [r9 + rcx*2]
        inc     word ptr [r9 + rdx*2]
        inc     word ptr [r9 + r10*2]
        inc     word ptr [r9 + rax*2]
        .endm

        .globl  solve
        .type   solve, @function
        .p2align 5
solve:
        push    r12
        mov     r12, rdx                           # out
        lea     r9, [rip + hist]

        # ---- 1. clear histogram ----
        vpxor   ymm0, ymm0, ymm0
        xor     eax, eax
1:      vmovdqa [r9 + rax], ymm0
        vmovdqa [r9 + rax + 32], ymm0
        vmovdqa [r9 + rax + 64], ymm0
        vmovdqa [r9 + rax + 96], ymm0
        add     eax, 128
        cmp     eax, 2048
        jb      1b

        # ---- 2. parse + scatter, 16 ids per iteration ----
        vmovdqa ymm1, ymmword ptr [rip + c_ascii0]
        vmovdqa ymm2, ymmword ptr [rip + c_mul]
        vmovdqa ymm3, ymmword ptr [rip + c_ones16]
        vmovdqu ymmword ptr [rdi + rsi], ymm1      # 64 bytes of '0' -> id 0
        vmovdqu ymmword ptr [rdi + rsi + 32], ymm1
        xor     r8d, r8d
        .p2align 4
2:      vmovdqu ymm0, ymmword ptr [rdi + r8]
        vmovdqu ymm4, ymmword ptr [rdi + r8 + 32]
        vpsubb  ymm0, ymm0, ymm1
        vpsubb  ymm4, ymm4, ymm1
        vpmaddubsw ymm0, ymm0, ymm2                # w0 = d0*100 + d1*10, w1 = d2
        vpmaddubsw ymm4, ymm4, ymm2
        vpmaddwd ymm0, ymm0, ymm3                  # 8 dword ids
        vpmaddwd ymm4, ymm4, ymm3
        vpackusdw ymm0, ymm0, ymm4                 # 16 word ids (order irrelevant)
        vextracti128 xmm4, ymm0, 1
        vmovq   rax, xmm0
        SCATTER4
        vpextrq rax, xmm0, 1
        SCATTER4
        vmovq   rax, xmm4
        SCATTER4
        vpextrq rax, xmm4, 1
        SCATTER4
        add     r8, 64
        cmp     r8, rsi
        jb      2b
        mov     word ptr [r9], 0                   # drop the padding's id 0

        .ifdef FORCE_SLOW
        jmp     slow
        .endif

        # ---- 3. per-lane top-3 / bottom-3 on 16-bit keys ----
        vmovdqa ymm3, ymmword ptr [rip + c_idx16]
        vmovdqa ymm4, ymmword ptr [rip + c_16w]
        vmovdqa ymm5, ymmword ptr [rip + c_63w]
        vmovdqa ymm15, ymmword ptr [rip + c_1024w]
        vpxor   ymm6, ymm6, ymm6                   # M1..M3 = 0
        vpxor   ymm7, ymm7, ymm7
        vpxor   ymm8, ymm8, ymm8
        vpcmpeqd ymm9, ymm9, ymm9                  # N1..N3 = 0xFFFF
        vpcmpeqd ymm10, ymm10, ymm10
        vpcmpeqd ymm11, ymm11, ymm11
        xor     eax, eax
        .p2align 4
3:      vmovdqa ymm0, ymmword ptr [r9 + rax]       # 16 counts
        vpminuw ymm0, ymm0, ymm5                   # saturate at 63
        vpsllw  ymm0, ymm0, 10
        vpor    ymm0, ymm0, ymm3                   # key = count<<10 | id
        vpaddw  ymm3, ymm3, ymm4
        INS_MAX vpminuw, vpmaxuw, ymm6, ymm7, ymm8, ymm0, ymm12, ymm13
        vpsubw  ymm1, ymm0, ymm15                  # (count-1)<<10 | id
        INS_MIN vpminuw, vpmaxuw, ymm9, ymm10, ymm11, ymm1, ymm12, ymm13
        add     eax, 32
        cmp     eax, 2016                          # 1008 counters (ids < 1000)
        jb      3b

        # ---- 4. fold 16 lanes -> 1 ----
        FOLD vpminuw, vpmaxuw, VPERMHALVES, 0x01, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        FOLD vpminuw, vpmaxuw, vpshufd,     0x4E, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        FOLD vpminuw, vpmaxuw, vpshufd,     0xB1, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        FOLD vpminuw, vpmaxuw, vpshuflw,    0xB1, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11

        # ---- 5. did the top count saturate?  then redo exactly ----
        vmovd   eax, xmm6
        and     eax, 0xFC00
        cmp     eax, 0xFC00
        je      slow

        vmovd   eax, xmm6
        vmovd   ecx, xmm7
        vmovd   r8d, xmm8
        vmovd   edx, xmm9
        vmovd   r10d, xmm10
        vmovd   r11d, xmm11
        and     eax, 1023
        and     ecx, 1023
        and     r8d, 1023
        and     edx, 1023
        and     r10d, 1023
        and     r11d, 1023
        jmp     finish

        # ---- slow path: exact 32-bit keys (count<<16 | id) ----
slow:
        vmovdqa ymm3, ymmword ptr [rip + c_idx16]
        vmovdqa ymm4, ymmword ptr [rip + c_16w]
        vmovdqa ymm5, ymmword ptr [rip + c_minadj]
        vpxor   ymm6, ymm6, ymm6
        vpxor   ymm7, ymm7, ymm7
        vpxor   ymm8, ymm8, ymm8
        vpcmpeqd ymm9, ymm9, ymm9
        vpcmpeqd ymm10, ymm10, ymm10
        vpcmpeqd ymm11, ymm11, ymm11
        xor     eax, eax
        .p2align 4
4:      vmovdqa ymm0, ymmword ptr [r9 + rax]
        vpunpcklwd ymm1, ymm3, ymm0                # ids 0-3,8-11  | count<<16
        vpunpckhwd ymm2, ymm3, ymm0                # ids 4-7,12-15 | count<<16
        vpaddw  ymm3, ymm3, ymm4
        INS_MAX vpminud, vpmaxud, ymm6, ymm7, ymm8, ymm1, ymm12, ymm13
        INS_MAX vpminud, vpmaxud, ymm6, ymm7, ymm8, ymm2, ymm12, ymm13
        vpaddd  ymm14, ymm1, ymm5                  # (count-1)<<16 | id
        vpaddd  ymm15, ymm2, ymm5
        INS_MIN vpminud, vpmaxud, ymm9, ymm10, ymm11, ymm14, ymm12, ymm13
        INS_MIN vpminud, vpmaxud, ymm9, ymm10, ymm11, ymm15, ymm12, ymm13
        add     eax, 32
        cmp     eax, 2016
        jb      4b
        FOLD vpminud, vpmaxud, VPERMHALVES, 0x01, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        FOLD vpminud, vpmaxud, vpshufd,     0x4E, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        FOLD vpminud, vpmaxud, vpshufd,     0xB1, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11
        vmovd   eax, xmm6
        vmovd   ecx, xmm7
        vmovd   r8d, xmm8
        vmovd   edx, xmm9
        vmovd   r10d, xmm10
        vmovd   r11d, xmm11
        movzx   eax, ax
        movzx   ecx, cx
        movzx   r8d, r8w
        movzx   edx, dx
        movzx   r10d, r10w
        movzx   r11d, r11w

        # ---- 6. products ----
finish:
        imul    rax, rcx
        imul    rax, r8
        mov     [r12], rax
        imul    rdx, r10
        imul    rdx, r11
        mov     [r12 + 8], rdx

        vzeroupper
        pop     r12
        ret
        .size   solve, .-solve
        .section .note.GNU-stack,"",@progbits
