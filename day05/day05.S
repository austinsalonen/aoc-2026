# day05.S -- AoC 2026 day 5 "Rhythmic Factory", x86-64 AVX-512 (F/BW/VL/VBMI/VBMI2)
# + BMI1/BMI2, no libc.  Tuned on an AMD Ryzen 7 255 (Zen 4).
#
# Exports the aoc.h contract: day05_load / day05_solve / day05_free.
#
# The input is one line of microwave buttons:  [A] [*A] [/A] [A->B] [oct] [bksp].
# Part 1: sum of every distinct value reachable from 0 in at most three presses.
# Part 2: sum of every distinct value reachable in any number of presses when the
#         screen holds four digits, i.e. a press whose result exceeds 9999 is a no-op.
#
# Parse: the buttons become a table of 256-byte records {type, A, B, constants,
#   handler, 128-byte lookup table}; [bksp] is [/10], [/1] is [*1].
#   For [/A] the record carries a reciprocal: M = ceil(2^K / A), K = 14 + bits(A), so
#   that x / A == (x * M) >> K exactly for every x < 2^14; M <= 2^15 fits a word.
# Part 1: a breadth-first search of depth 3 with a general 64-bit scalar evaluator:
#   only a value's first appearance can lead anywhere new, so only the values first
#   seen at depth 0, 1, 2 are expanded (here 18 of them, 162 evaluations instead of
#   n + n^2 + n^3 = 819).  Values below 10000 are deduplicated in their own byte
#   array, which part 1 clears again from its queue; larger ones in a small list.
# Part 2: breadth-first closure over the 10000 possible screen values, which all fit
#   in 16 bits: a queue of words, 32 taken at a time into a zmm, every button applied
#   to all 32 lanes with word arithmetic:
#     [A]      10x + A            vpaddw on the block's 10x; valid iff x < THR(A)
#     [*A]     x*A                vpmullw; valid iff x < THR(A) = 9999/A + 1, so the
#                                 16-bit product never needs an overflow check
#     [/A]     ((x*M) >> 16) >> (K-16)        vpmulhuw + vpsrlw
#     [A->B]   x = 100 hi + lo (hi by a vpmulhuw reciprocal); x + 156 hi has bytes lo,
#              hi, and one vpermi2b looks both up in a 128-byte table of two-digit
#              replacements, vpmaddubsw (1, 100) puts the number back together.
#              [0->B] (a leading zero is no digit) adds two masked offsets that move
#              hi < 10 and x < 10 to extra table entries.  Lanes left unchanged are x
#              itself, already seen, and are dropped.
#     [oct]    the same with a 64-entry table and vpermb: bytes x & 63 and x >> 6 are
#              two octal digits each; x >= 4096 would need a fifth digit (>= 10000)
#   Quotients are small and mostly seen already, so [/A] lanes below 1024 are also
#   tested against a bitmap of seen values in two zmm registers (vpermi2b on y >> 3,
#   then bit y & 7), rebuilt from the visited bytes every 8 blocks (vpcmpeqb into a
#   mask, kmovq).  Stale bits only let a few seen values through.
#   Each button's kept lanes are packed with vpcompressw into a register and stored
#   (compressing straight to memory is slow on Zen 4) as a list of candidates, about
#   75 per block.  The candidates are tested-and-cleared in the byte visited array
#   (1 = unseen) without branches: 16 at a time, a bit per candidate is collected in
#   a GPR, and a ymm vpcompressw by that mask appends the new ones to the queue with
#   one store.  A block's list is only tested after the next block's buttons ran
#   (two buffers), so it is never reloaded while its compress stores are in flight;
#   only whole chunks of 16 are tested and the rest moves ahead of the next list.
#   The sum is a vector of dword lane sums (vpmaddwd) over everything dequeued.
#
# Handle layout (one anonymous mmap, page aligned, zero filled):
#   [0]       n        qword, bytes of input
#   [8]       maplen   qword
#   [16]      nbtn     dword, set by solve
#   [0x40]    buttons  up to 32 records of 256 bytes
#   [0x2100]  bitmap   128 bytes, seen bits of 0..1023 (part 2 filter, stale)
#   [0x2400]  stage    2 x 0x900 bytes: candidate word lists, double buffered
#   [0x3800]  vis      10016 bytes, one per screen value (+ 16 seen padding values)
#   [0x6000]  queue    10032 words in part 2; part 1 uses it as up to 820 qwords
#   [0x10000] big      1024 qwords, part 1 values >= 10000
#   [0x12000] vis1     10000 bytes, part 1's seen flags, all zero between calls
#   [0x15000] text     n bytes of input, followed by >= 64 zero bytes

        .set    H_N,        0
        .set    H_MAPLEN,   8
        .set    H_NBTN,     16
        .set    BT,         0x40
        .set    BT_STRIDE,  256
        .set    BT_SHIFT,   8
        .set    BMAP,       0x2100              # 128 bytes: seen bits of 0..1023 (stale)
        .set    STAGE,      0x2400              # 2 buffers of 32 x 32 words + padding
        .set    STAGE_SWAP, 0x900               # xor to switch buffers
        .set    VIS,        0x3800
        .set    VIS_BYTES,  10016
        .set    QUEUE,      0x6000
        .set    BIG,        0x10000
        .set    BIG_MAX,    1024
        .set    VIS1,       0x12000             # 10000 bytes, part 1's seen flags: zero
                                                #  between calls (part 1 clears its own)
        .set    TEXT,       0x15000
        .set    LIMIT,      10000

        .set    B_TYPE,     0                   # dword: T_*
        .set    B_A,        4                   # dword
        .set    B_B,        8                   # dword
        .set    B_M,        12                  # dword, reciprocal of A (T_DIV)
        .set    B_K,        16                  # dword, shift for M (T_DIV)
        .set    B_THR,      20                  # word: [A], [*A] stay below 10000 iff x < THR
        .set    B_S,        24                  # qword: K - 16, for the word form of [/A]
        .set    B_H,        32                  # qword, address of the part 2 vector handler
        .set    B_TAB,      128                 # 128 bytes, byte lookup table (T_REPL*, T_OCT)
        .set    T_APPEND,   0
        .set    T_MUL,      1
        .set    T_DIV,      2
        .set    T_REPL,     3
        .set    T_OCT,      4
        .set    T_REPL0,    5                   # [0->B]: leading zeros are not digits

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
        mov     r8d, [rdi + B_A]                # the byte table, see .L2_repl
        mov     r9d, [rdi + B_B]
        test    r8d, r8d
        jnz     1f
        mov     dword ptr [rdi + B_TYPE], T_REPL0
1:      xor     r10d, r10d                      # T[10t+u] = 10 t' + u' (t' = t->B if t == A)
.Lp_rt:
        mov     eax, r10d
        cmp     eax, r8d
        cmove   eax, r9d
        lea     eax, [rax + rax*4]
        add     eax, eax                        # 10 t'
        xor     edx, edx
        imul    ebx, r10d, 10
        add     rbx, rdi                        # &T[10t] - B_TAB
.Lp_ru:
        mov     r12d, edx
        cmp     r12d, r8d
        cmove   r12d, r9d
        add     r12d, eax
        mov     [rbx + rdx + B_TAB], r12b
        inc     edx
        cmp     edx, 10
        jb      .Lp_ru
        inc     r10d
        cmp     r10d, 10
        jb      .Lp_rt
        xor     edx, edx                        # T[100+d]: d as a leading digit (0 for 0),
.Lp_rl:                                         # T[110+d]: d as the whole number; 120.. = 0
        mov     eax, edx
        cmp     eax, r8d
        cmove   eax, r9d
        mov     [rdi + B_TAB + 110 + rdx], al
        test    edx, edx
        cmovz   eax, edx
        mov     [rdi + B_TAB + 100 + rdx], al
        inc     edx
        cmp     edx, 10
        jb      .Lp_rl
        jmp     .Lp_next
.Lp_append:
        mov     dword ptr [rdi + B_TYPE], T_APPEND
        xor     r8d, r8d                        # THR = (9999 - A) / 10 + 1, or 0
        cmp     eax, LIMIT
        jae     1f
        mov     r8d, 9999 + 10
        sub     r8d, eax
        imul    r8, r8, 0xCCCD                  # / 10 (exact below 2^16)
        shr     r8, 19
1:      mov     [rdi + B_THR], r8w
        jmp     .Lp_next
.Lp_mul:
        inc     rsi
        call    .Lnum
.Lp_mul_a:
        mov     [rdi + B_A], eax
        mov     dword ptr [rdi + B_TYPE], T_MUL
        mov     r8d, eax                        # THR = 9999 / A + 1, or 0xffff for A = 0
        mov     eax, 0xffff
        test    r8d, r8d
        jz      1f
        mov     eax, 9999
        xor     edx, edx
        div     r8d
        inc     eax
1:      mov     [rdi + B_THR], ax
        jmp     .Lp_next
.Lp_oct:
        mov     dword ptr [rdi + B_TYPE], T_OCT
        xor     edx, edx                        # T[v] = 10 (v >> 3) + (v & 7), v < 64
.Lp_ot:
        mov     eax, edx
        shr     eax, 3
        lea     eax, [rax + rax*4]
        mov     r8d, edx
        and     r8d, 7
        lea     eax, [r8 + rax*2]
        mov     [rdi + B_TAB + rdx], al
        inc     edx
        cmp     edx, 64
        jb      .Lp_ot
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
        cmp     eax, 1
        je      .Lp_mul_a                       # [/1] is [*1]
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
        div     r8                              # M = ceil(2^K / A) <= 2^15
        mov     [rdi + B_M], eax
        sub     r9d, 16                         # A >= 2: K >= 16
        mov     [rdi + B_S], r9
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

# ---- part 1: every value within three presses ------------------------------
# Only a value's first appearance matters (the values within k presses are those at
# breadth-first distance <= k), so this is a breadth-first search of depth 3 over
# a qword queue: here a few dozen evaluations instead of n + n^2 + n^3.
        xor     r12d, r12d                      # part 1 sum
        xor     r13d, r13d                      # entries in big
        xor     ebx, ebx                        # queue head
        xor     ebp, ebp                        # queue tail
        xor     edi, edi
        call    .Lins1                          # 0 presses
        mov     dword ptr [rsp], 3              # levels left to expand
.L1_level:
        mov     [rsp + 48], rbp                 # end of this level
.L1_node:
        cmp     rbx, [rsp + 48]
        jae     .L1_level_done
        mov     r8, [r15 + QUEUE + rbx*8]       # v
        inc     rbx
        lea     r9, [r15 + BT]
.L1_btn:
        mov     rdi, r8
        mov     rsi, r9
        call    .Leval
        mov     rdi, rax
        call    .Lins1                          # summed and queued if new
        add     r9, BT_STRIDE
        cmp     r9, r14
        jb      .L1_btn
        jmp     .L1_node
.L1_level_done:
        dec     dword ptr [rsp]
        jnz     .L1_level
        mov     rax, [rsp + 32]
        mov     [rax], r12
        xor     ebx, ebx                        # clear the flags of everything queued
.L1_clear:
        mov     rax, [r15 + QUEUE + rbx*8]
        cmp     rax, LIMIT
        jae     1f
        mov     byte ptr [r15 + VIS1 + rax], 0
1:      inc     rbx
        cmp     rbx, rbp
        jb      .L1_clear

# ---- part 2: closure over the 10000 screen values -----------------------------
        vpbroadcastb zmm0, [rip + .Lone]        # here vis[x] = 1 means x is unseen
        call    .Lfill_vis
        mov     byte ptr [r15 + VIS], 0         # 0 is visited and queued
        vpxor   xmm0, xmm0, xmm0                # 10000..10015: distinct padding, seen
        vmovdqu [r15 + VIS + LIMIT], xmm0
        vmovdqu ymm6, [rip + .Lpad16]
        mov     word ptr [r15 + QUEUE], 0
        xor     ebx, ebx                        # queue head
        mov     r12d, 1                         # queue tail
        lea     r13, [r15 + VIS]
        lea     r14, [r15 + QUEUE]
        mov     ebp, [r15 + H_NBTN]
        shl     ebp, BT_SHIFT
        lea     rbp, [r15 + BT + rbp]           # end of the button table
        vpxor   xmm15, xmm15, xmm15             # dword lane sums
        vmovdqu16 zmm14, [rip + .Lidx32]        # 0..31
        vpbroadcastw zmm9, [rip + .Lw10]
        vpbroadcastw zmm10, [rip + .Lw1_100]    # byte pair weights 1, 100
        vpbroadcastw zmm17, [rip + .Lw5243]     # x / 100 = (x * 5243) >> 19, x < 2^14
        vpbroadcastw zmm18, [rip + .Lw156]      # 256 - 100
        vpbroadcastw zmm19, [rip + .Lw1000]
        vpbroadcastw zmm20, [rip + .Lw25600]    # 100 << 8
        vpbroadcastw zmm21, [rip + .Lw110]
        vpbroadcastw zmm23, [rip + .Lw4096]
        vpbroadcastw zmm24, [rip + .Lw1]
        mov     rax, 0xAAAAAAAAAAAAAAAA         # byte 1 of every word
        kmovq   k6, rax
        vpbroadcastw zmm7, [rip + .Lw7]
        vpbroadcastw zmm28, [rip + .Lw1024]
        vpxord  xmm25, xmm25, xmm25
        vpxord  xmm26, xmm26, xmm26             # small-value bitmap: nothing yet
        vpxord  xmm27, xmm27, xmm27
        mov     r8d, 1                          # blocks until the bitmap is refreshed
        xor     r11d, r11d                      # stage buffer to fill: 0 / STAGE_SWAP
        lea     r10, [r15 + STAGE + STAGE_SWAP] # end of the other one's candidates: none
        lea     r9, [r15 + STAGE]               # write cursor of the one being filled
.L2_block:
        mov     rax, r12
        sub     rax, rbx                        # values left in the queue
        cmp     rax, 32
        jb      .L2_short                       # rare: only at the start and the end
        vmovdqu16 zmm12, [r14 + rbx*2]          # x: 32 queued values, one per word
        add     rbx, 32
.L2_go:
        dec     r8d
        jz      .L2_refresh
.L2_go2:
        vpmaddwd zmm0, zmm12, zmm24             # pairs summed into dwords
        vpaddd  zmm15, zmm15, zmm0
        vpmullw zmm8, zmm12, zmm9               # 10 x, shared by the [A] buttons
        lea     rsi, [r15 + BT]
.L2_btn:
        jmp     qword ptr [rsi + B_H]
.L2_append:                                     # x*10 + A
        vpbroadcastw zmm1, [rsi + B_A]
        vpaddw  zmm0, zmm8, zmm1
        jmp     .L2_thr
.L2_mul:                                        # x*A
        vpbroadcastw zmm1, [rsi + B_A]
        vpmullw zmm0, zmm12, zmm1
.L2_thr:                                        # below 10000 iff x < THR (no overflow
        vpbroadcastw zmm1, [rsi + B_THR]        #  check needed on the 16-bit product)
        vpcmpuw k1, zmm12, zmm1, 1
        jmp     .L2_keep
.L2_div:                                        # ((x*M) >> 16) >> (K-16) == x/A
        vpbroadcastw zmm1, [rsi + B_M]
        vpmulhuw zmm0, zmm12, zmm1
        vpsrlw  zmm0, zmm0, [rsi + B_S]
        vpcmpw  k1, zmm0, zmm12, 4              # x/A != x unless x = 0
        vpsrlw  zmm1, zmm0, 3                   # quotients are small and mostly seen:
        vpermi2b zmm1, zmm26, zmm27             #  drop those below 1024 whose bit is
        vpandd  zmm2, zmm0, zmm7                #  set in the (slightly stale) bitmap
        vpsllvw zmm2, zmm24, zmm2               # 1 << (y & 7)
        vpcmpuw k2, zmm0, zmm28, 1
        vptestmw k2{k2}, zmm1, zmm2
        kandnd  k1, k2, k1
        jmp     .L2_keep
.L2_repl0:                                      # [0->B]: x = 100 hi + lo, but a leading
        vpmulhuw zmm1, zmm12, zmm17             #  0 is not a digit (see the tables)
        vpsrlw  zmm1, zmm1, 3                   # hi = x / 100
        vpmullw zmm1, zmm1, zmm18
        vpaddw  zmm1, zmm1, zmm12               # bytes lo, hi = x + 156 hi
        vpcmpuw k1, zmm12, zmm19, 1
        vpaddw  zmm1{k1}, zmm1, zmm20           # hi < 10: T[100 + hi]
        vpcmpuw k1, zmm12, zmm9, 1
        vpaddw  zmm1{k1}, zmm1, zmm21           # x < 10: T[110 + x]
        jmp     .L2_repl_look
.L2_repl:                                       # replace digit A != 0 by B: x = 100 hi + lo
        vpmulhuw zmm1, zmm12, zmm17
        vpsrlw  zmm1, zmm1, 3                   # hi = x / 100
        vpmullw zmm1, zmm1, zmm18
        vpaddw  zmm1, zmm1, zmm12               # bytes lo, hi = x + 156 hi
.L2_repl_look:
        vmovdqu64 zmm16, [rsi + B_TAB]          # T[lo], T[hi]: two-digit replacements
        vpermi2b zmm1, zmm16, [rsi + B_TAB + 64]
        vpmaddubsw zmm0, zmm1, zmm10            # 100 T[hi] + T[lo]
        vpcmpw  k1, zmm0, zmm12, 4              # no digit A: x itself, already seen
        jmp     .L2_keep
.L2_oct:                                        # decimal digits = octal digits
        vpsllw  zmm1, zmm12, 2                  # byte 1 = x >> 6 (vpermb reads 6 bits)
        vpblendmb zmm1{k6}, zmm12, zmm1         # byte 0 = x & 63
        vpermb  zmm0, zmm1, [rsi + B_TAB]
        vpmaddubsw zmm0, zmm0, zmm10            # 100 T[x >> 6] + T[x & 63]
        vpcmpuw k1, zmm12, zmm23, 1             # else a fifth digit
.L2_keep:
        vpcompressw zmm1{k1}{z}, zmm0           # append the kept lanes to the candidates
        vmovdqu16 [r9], zmm1
        kmovd   eax, k1
        popcnt  eax, eax
        lea     r9, [r9 + rax*2]
        add     rsi, BT_STRIDE
        cmp     rsi, rbp
        jb      .L2_btn
        xor     r11d, STAGE_SWAP                # the previous block's candidates: their
        lea     rdi, [r15 + STAGE + r11]        #  compress stores have left the store
        mov     [rsp + 16], r10                 #  queue by now.  Whole chunks of 16 only:
        mov     rax, r10
        sub     rax, rdi
        and     rax, -32
        lea     r10, [rdi + rax]
        call    .L2_flush
        vmovdqu ymm0, [rdi]                     # the rest (< 16) moves to the front of
        lea     rax, [r15 + STAGE + r11]        #  this buffer, ahead of the next block's
        vmovdqu [rax], ymm0
        mov     rdx, [rsp + 16]
        sub     rdx, rdi
        mov     r10, r9                         # this block's are pending now
        lea     r9, [rax + rdx]
        jmp     .L2_block

.L2_short:                                      # fewer than 32 queued (rax), maybe none:
        mov     [rsp + 16], r10                 #  flush everything pending, padded with
        mov     [rsp + 24], r9                  #  seen dummies
        lea     rdi, [r15 + STAGE + r11]        # the leftovers ahead of the cursor ...
        mov     r10, r9
        vmovdqu [r9], ymm6
        call    .L2_flush
        mov     ecx, r11d
        xor     ecx, STAGE_SWAP
        lea     rdi, [r15 + STAGE + rcx]        # ... and the previous block's
        mov     r10, [rsp + 16]
        vmovdqu [r10], ymm6
        call    .L2_flush
        mov     ecx, r11d
        xor     ecx, STAGE_SWAP
        lea     r10, [r15 + STAGE + rcx]        # nothing pending now
        lea     r9, [r15 + STAGE + r11]
        mov     rax, r12
        sub     rax, rbx
        cmp     r9, [rsp + 24]                  # was there anything?
        jne     .L2_block
        cmp     r10, [rsp + 16]
        jne     .L2_block
        jmp     .L2_partial
.L2_refresh:                                    # every 8 blocks: bitmap of seen 0..1023
        mov     r8d, 8
        .irp    c, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        vpcmpeqb k1, zmm25, [r13 + 64*\c]       # vis[x] == 0: seen
        kmovq   [r15 + BMAP + 8*\c], k1
        .endr
        vmovdqu64 zmm26, [r15 + BMAP]
        vmovdqu64 zmm27, [r15 + BMAP + 64]
        jmp     .L2_go2
.L2_partial:
        test    rax, rax
        jz      .L2_done
        vpbroadcastw zmm0, eax
        vpcmpuw k1, zmm14, zmm0, 1              # lane valid iff idx < left
        vmovdqu16 zmm12{k1}{z}, [r14 + rbx*2]   # 0 in the spare lanes: nothing new there
        mov     rbx, r12                        # the block covers everything queued so far
        jmp     .L2_go

# Test-and-clear the candidate words [rdi, r10), in chunks of 16 (the last one is
# padded with seen dummies by the caller where needed), and queue those that were
# unseen, in order.  Branch free: a bit per candidate is collected in ecx (lane 15
# first), and vpcompressw packs the new ones for one store per chunk.  Duplicates
# within a chunk see the clear.  Four candidates come from one qword load (bextr
# splits it): the loop is bound by loads and stores, not by ALU ops.
# Returns rdi at the end of the last chunk.  Clobbers rax, rcx, rdx, ymm0, ymm1, k1.
.L2_flush:
        cmp     rdi, r10
        jae     .L2_flushed
        push    rbp
        push    r9
        push    r8
        push    rsi
        mov     ebp, 0x1010                     # bextr controls: words 1, 2, 3
        mov     r9d, 0x1020
        mov     esi, 0x1030
        .p2align 6
.L2_chunk:
        xor     ecx, ecx
        .irp    q, 24, 16, 8, 0                 # lanes 15..0
        mov     r8, [rdi + \q]                  # four candidates per load
        .irp    w, 3, 2, 1, 0
        .if     \w == 3
        bextr   rax, r8, rsi
        .elseif \w == 2
        bextr   rax, r8, r9
        .elseif \w == 1
        bextr   rax, r8, rbp
        .else
        movzx   eax, r8w
        .endif
        movzx   edx, byte ptr [r13 + rax]       # 1 = unseen
        mov     byte ptr [r13 + rax], 0
        lea     ecx, [rdx + rcx*2]
        .endr
        .endr
        kmovw   k1, ecx
        vmovdqu ymm0, [rdi]
        vpxor   xmm1, xmm1, xmm1
        vpcompressw ymm1{k1}{z}, ymm0
        vmovdqu [r14 + r12*2], ymm1
        popcnt  ecx, ecx
        add     r12, rcx
        add     rdi, 32
        cmp     rdi, r10
        jb      .L2_chunk
        pop     rsi
        pop     r8
        pop     r9
        pop     rbp
.L2_flushed:
        ret

.L2_done:
        vextracti64x4 ymm0, zmm15, 1            # part 2 = sum of the lane sums
        vpaddd  ymm0, ymm0, ymm15
        vextracti128 xmm1, ymm0, 1
        vpaddd  xmm0, xmm0, xmm1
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


        .type   .Lfill_vis, @function
# Fill the visited array with ymm0.  Clobbers rax, rdx.
.Lfill_vis:
        lea     rax, [r15 + VIS]
        lea     rdx, [rax + VIS_BYTES]
.Lcv_loop:
        vmovdqa [rax], ymm0
        add     rax, 32
        cmp     rax, rdx
        jb      .Lcv_loop
        ret
        .size   .Lfill_vis, .-.Lfill_vis


        .type   .Leval, @function
# rax = button rsi applied to rdi (64-bit, no size limit).  Clobbers rcx, rdx, rdi, r10, r11.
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
        cmp     rdi, 1 << 14
        jae     1f
        mov     eax, [rsi + B_M]                # x < 2^14: (x*M) >> K, see parse
        imul    eax, edi
        mov     edx, [rsi + B_K]
        shrx    eax, eax, edx
        ret
1:      xor     edx, edx
        div     rcx
        ret
.Le_more2:
        mov     rax, rdi
        mov     r10d, 1                         # place value
        xor     r11d, r11d                      # result
        cmp     dword ptr [rsi + B_TYPE], T_OCT
        je      .Le_oct
.Le_repl:                                       # [A->B], digit by digit; 0 is the digit 0
        mov     rdi, rax
        movabs  rdx, 0xCCCCCCCCCCCCCCCD         # x / 10 = (x * ceil(2^67 / 10)) >> 67
        mulx    rax, rdx, rdi
        shr     rax, 3
        lea     rdx, [rax + rax*4]
        add     rdx, rdx
        sub     rdi, rdx                        # digit
        cmp     rdi, rcx
        cmove   edi, dword ptr [rsi + B_B]
        imul    rdi, r10
        add     r11, rdi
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
# Part 1 insert of rdi: if unseen, add it to the sum r12 and queue it at rbp.
# Clobbers rax, rcx; keeps rdi.
.Lins1:
        cmp     rdi, LIMIT
        jae     .Lins1_big
        cmp     byte ptr [r15 + VIS1 + rdi], 0
        jne     .Lins1_ret
        mov     byte ptr [r15 + VIS1 + rdi], 1
        add     r12, rdi
        mov     [r15 + QUEUE + rbp*8], rdi
        inc     rbp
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
        mov     [r15 + QUEUE + rbp*8], rdi
        inc     rbp
        ret
        .size   .Lins1, .-.Lins1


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
        .int    .L2_repl0 - .Lhandlers
        .p2align 5
.Lpad16:  .short 10000, 10001, 10002, 10003, 10004, 10005, 10006, 10007
          .short 10008, 10009, 10010, 10011, 10012, 10013, 10014, 10015
.Lidx32:  .short 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
          .short 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
.Lw1_100: .byte 1, 100
.Lw10:    .short 10
.Lw5243:  .short 5243
.Lw156:   .short 156
.Lw1000:  .short 1000
.Lw25600: .short 100 << 8
.Lw110:   .short 110
.Lw4096:  .short 4096
.Lw1:     .short 1
.Lw7:     .short 7
.Lw1024:  .short 1024
.Lone:    .byte 1

        .section .note.GNU-stack,"",@progbits
