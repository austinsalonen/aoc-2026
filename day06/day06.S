# day06.S -- AoC 2026 day 6 "Obscured Airfield", x86-64 AVX-512 (F/BW/VL/VBMI) + BMI2, no libc.
#
# Exports the aoc.h contract: day06_load / day06_solve / day06_free, plus
#   int day06_solve_with(void *h, int64_t *p1, int64_t *p2, const int32_t params[7])
# where params = {query id, x1, y1, x2, y2, x3, y3} are the light to locate and the
# coordinates of lights 1, 2 and 3.  day06_solve uses the puzzle's values
# (2026 and (47,30), (29,59), (56,35)); the driver passes the example's for its test.
#
# The input is an adjacency list, one line per light: "ID-ID,ID,ID\n" (the list may be
# empty).  The lights form an n x n grid, n odd, with arbitrary IDs below 65536.
# Part 1: the ID of the light in the middle of the grid.
# Part 2: the coordinates of one light once lights 1, 2 and 3 are placed as given;
#         reported as x*100 + y (31,38 -> 3138).
#
# Every light has a 24-byte record indexed by its raw ID: eight u16 wire slots, a dword
# holding the sum of its neighbours' IDs (24 bits) and its number of wires (8 bits),
# and its grid position once known.
#
# Parse (AVX-512, written for an AMD Ryzen 7 255 / Zen 4): pass 1 stores the position
#   of every separator (non-digit) as a u16, two vpcompressw per 64 bytes.  Pass 2 takes
#   16 numbers per step: number k ends at separator k and starts after separator k-1,
#   so with at most 4 digits the 16 numbers lie in the 128 bytes after the step's
#   first start; one vpermi2b gathers each number's 4 bytes into a dword (zero-masked
#   above its length), vpmaddubsw/vpmaddwd make the IDs, a second vpermi2b fetches the
#   separators ('-' marks a line's light A), a prefix max over the lanes (valignd +
#   vpmaxsd, carried across steps without a loop-carried chain) gives every number its
#   A and its position in A's list, and vpcompressd (into a register, then a plain
#   store) keeps the list entries: the wires.  A scalar loop then applies the wires to
#   the records (two read-modify-writes each, no data-dependent branch).  A text of
#   64 KB or more, a number of 5+ digits or an empty number (none in the input) use
#   the original scalar parse below instead.
# Scalar parse: 64 bytes at a time, vpsubb/vpmaxub/vpcmpeqb classify each byte as digit or
#   not, two vpmovmskb give a 64-bit separator mask and tzcnt/blsr walk the separators.
#   The digits before a separator are the low nibbles of the 4 bytes before it: pext
#   packs them, a mask by length drops the bytes that are not digits, pdep spreads them
#   16 bits apart and one multiply by (1000,100,10,1) sums them (5..8 digits are done
#   out of line with a SWAR fold).  Each number then updates two records: its own gets
#   the line's light in slot (wires & 3) and the line's light gets it in slot 4 + k,
#   k being its position in the list, and both gain (ID | 1 << 24).  The line's
#   light is kept in registers (its dword as of the '-', plus what the line added) and
#   its record is rewritten with a plain store, so the only load per number is the
#   other light's dword: read-modify-write chains on one record cost more than the
#   instructions they save.  There is no data-dependent branch: after a '-' the number
#   is the line's light itself, and both updates degenerate to storing 0 into its own
#   free slots and adding 0.
# Grid recovery without BFS: a corner c0 (two wires) is (0,0); row 0 is walked along
#   the boundary (the neighbour with <= 3 wires that is not the previous light) until
#   the next corner, giving n.  Then every other light is a subtraction: the light
#   above (i,j) is  sum(i,j) - (i-1,j) - (i+1,j) - (i,j-1),  because in a grid those
#   are the only other neighbours.  The grid array has a zero border and ID 0 is never
#   a light, so missing neighbours contribute 0 and the recurrence needs no edge
#   cases.  Row j depends only on rows j-1 and j-2, so the cells of a row are
#   independent: 16 cells at a time, vpgatherdd fetches the sums of the row above and
#   three vpmovzxwd loads its neighbours, then a scalar pass marks the cells placed.
#   The centre is read straight from
#   the array.  Each cell must be a fresh light and the wires of all cells must add up
#   to twice the wires parsed.  The next solve resets the records of IDs up to the
#   largest one seen and the grid rows used, with zmm stores (a failed solve resets
#   all 65536 records).
# Part 2: the drawing is the grid under one of the 8 symmetries of the square plus an
#   offset.  Each symmetry is tried: light 1 fixes the offset, lights 2 and 3 must land on
#   their spots, and the query's position follows.  Two symmetries placing the query at
#   different spots is reported as an error, as is no fit.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]         n        qword, bytes of text (a trailing newline is added if missing)
#   [8]         maplen   qword
#   [16]        prevn    dword, n of the last successful solve (its grid is still there)
#   [20]        dirty    dword, set while a solve runs: records may hold stale data
#   [0x1000]    node     65536 x 24-byte records, indexed by light ID
#   [0x181000]  grid     (n+2) rows of STRIDE u16 IDs, zero border
#   [0x18A000]  text     n bytes of input, followed by >= 256 zero bytes
#   [sepoff] [edgeoff] [slotoff]  tables of the AVX-512 parse (offsets in the header)
#
# Error codes from solve: 1 an ID >= 65536 or longer than 8 digits, 2 no corner,
#   3 not an n x n grid (n <= 127) or lights outside it, 4 a light named in params is
#   missing, 5 lights 1,2,3 fit no symmetry, 6 the query is ambiguous.

        .set    H_N,        0
        .set    H_MAPLEN,   8
        .set    H_PREVN,    16
        .set    H_DIRTY,    20
        .set    H_SEPOFF,   24                  # offsets of the AVX-512 parse's tables
        .set    H_EDGEOFF,  32
        .set    H_SLOTOFF,  40
        .set    H_PREVMAX,  48                  # dword, largest ID of the last successful solve
        .set    NODE,       0x1000
        .set    NODE_BYTES, 0x180000            # 65536 * 24
        .set    GRID,       0x181000
        .set    GRID_BYTES, 0x9000
        .set    TEXT,       0x18A000
        .set    STRIDE,     130                 # grid row, u16 cells: n + 2 for n <= 128

        .set    R_ADJ,      0                   # 8 x u16 neighbour IDs: 0-3 from its own
                                                #   appearances in lists, 4-7 its own list
        .set    R_SUM,      16                  # dword: sum of neighbour IDs | wires << 24
        .set    R_DEG,      19                  # the wires byte of that dword
        .set    R_CI,       20                  # dword: i | j << 8 | 1 << 16 once placed
        .set    R_CJ,       21
        .set    R_PLACED,   22

        .intel_syntax noprefix
        .text

        .globl  day06_load
        .type   day06_load, @function
# void *day06_load(const char *path)
day06_load:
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

        lea     r13, [r12 + TEXT + 256 + 63]    # text + 256 slack, 64 rounded
        and     r13, -64
        mov     [rsp], r13                      # separator table: 2 (n + 1) + slack
        lea     r13, [r13 + 2*r12 + 256 + 63]
        and     r13, -64
        mov     [rsp + 8], r13                  # wires: 4 n + slack
        lea     r13, [r13 + 4*r12 + 256 + 63]
        and     r13, -64
        mov     [rsp + 16], r13                 # list positions: n + slack
        lea     r14, [r13 + r12 + 256 + 4095]   # page rounded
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
        mov     rax, [rsp]
        mov     [r15 + H_SEPOFF], rax
        mov     rax, [rsp + 8]
        mov     [r15 + H_EDGEOFF], rax
        mov     rax, [rsp + 16]
        mov     [r15 + H_SLOTOFF], rax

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
        test    r13, r13                        # make sure the text ends in '\n'
        jz      .Lnl_add
        cmp     byte ptr [r15 + TEXT + r13 - 1], 10
        je      .Lnl_ok
.Lnl_add:
        mov     byte ptr [r15 + TEXT + r13], 10
        inc     r13
.Lnl_ok:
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
        .size   day06_load, .-day06_load


        .globl  day06_solve
        .type   day06_solve, @function
# int day06_solve(void *h, int64_t *part1, int64_t *part2)
day06_solve:
        lea     rcx, [rip + .Lpuzzle_params]
        # fall through
        .size   day06_solve, .-day06_solve

        .globl  day06_solve_with
        .type   day06_solve_with, @function
# int day06_solve_with(void *h, int64_t *part1, int64_t *part2, const int32_t params[7])
#   params = {query id, x1, y1, x2, y2, x3, y3}
day06_solve_with:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 152
        # [rsp+0] part1*  [rsp+8] part2*  [rsp+16] params
        # [rsp+24..55] grid (i,j) dword pairs of query, light 1, light 2, light 3
        # [rsp+56] part 2 found flag  [rsp+60] part 2 result
        # [rsp+72] a zero dword, the cmov source for 'nothing' after a '-'
        # [rsp+80..99] masks keeping the last 1..4 nibbles of a pext'ed dword
        # [rsp+120] separators  [rsp+128] newlines  [rsp+136] empty numbers (dword)
        # [rsp+144] n, bytes of text
        mov     [rsp], rsi
        mov     [rsp + 8], rdx
        mov     [rsp + 16], rcx
        mov     r15, rdi                        # h
        vpxor   xmm0, xmm0, xmm0
        vmovdqu [rsp + 64], xmm0
        mov     dword ptr [rsp + 84], 0xf000
        mov     dword ptr [rsp + 88], 0xff00
        mov     dword ptr [rsp + 92], 0xfff0
        mov     dword ptr [rsp + 96], 0xffff
        vmovdqu [rsp + 120], xmm0
        mov     dword ptr [rsp + 136], 0

        # ---- reset what the previous solve touched: the records of IDs up to its
        # largest, and the grid rows it used (zmm stores) ----
        cmp     dword ptr [r15 + H_DIRTY], 0
        jne     .Lclear_all
        mov     r9d, [r15 + H_PREVN]
        test    r9d, r9d
        jz      .Lclear_done                    # nothing yet: all zero from the mmap
        vpxord  zmm0, zmm0, zmm0
        mov     eax, [r15 + H_PREVMAX]
        inc     eax
        lea     rcx, [rax + rax*2]
        lea     rcx, [r15 + rcx*8 + NODE]       # end of the last record
        lea     rdi, [r15 + NODE]
.Lclr_rec:
        vmovdqa64 [rdi], zmm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      .Lclr_rec
        lea     eax, [r9 + 2]
        imul    eax, eax, STRIDE * 2
        lea     rcx, [r15 + rax + GRID]         # end of row prevn + 1
        lea     rdi, [r15 + GRID]
.Lclr_rows:
        vmovdqa64 [rdi], zmm0
        add     rdi, 64
        cmp     rdi, rcx
        jb      .Lclr_rows
        jmp     .Lclear_done
.Lclear_all:                                    # the last solve failed: reset every record
        vpxor   ymm0, ymm0, ymm0
        lea     rdi, [r15 + NODE]
        mov     ecx, NODE_BYTES / 128
.Lclr_all:
        vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        vmovdqa [rdi + 64], ymm0
        vmovdqa [rdi + 96], ymm0
        sub     rdi, -128
        dec     ecx
        jnz     .Lclr_all
                                                # and the grid array
        lea     rdi, [r15 + GRID]
        mov     ecx, GRID_BYTES / 128
.Lclr_grid:
        vmovdqa [rdi], ymm0
        vmovdqa [rdi + 32], ymm0
        vmovdqa [rdi + 64], ymm0
        vmovdqa [rdi + 96], ymm0
        sub     rdi, -128
        dec     ecx
        jnz     .Lclr_grid
.Lclear_done:
        mov     dword ptr [r15 + H_DIRTY], 1

        # ---- parse, AVX-512 path (falls back to the scalar parse below if the text
        # is 64 KB or more, or holds a number of 5+ digits or an empty number) ----
        mov     r8, [r15 + H_N]
        cmp     r8, 65000
        jae     .Lslow_parse
        lea     r14, [r15 + TEXT]
        mov     r11, [r15 + H_SEPOFF]
        add     r11, r15                        # separator table (u16 positions)
        mov     word ptr [r11 - 2], -1          # sentinel: "separator -1", next start 0
        vpbroadcastb zmm20, byte ptr [rip + .Lc30]
        vpbroadcastb zmm21, byte ptr [rip + .Lc9]
        vmovdqa64 zmm4, [rip + .Lwidx0]         # words 0..31
        vpbroadcastw zmm6, word ptr [rip + .Lw32]
        vpaddw  zmm5, zmm4, zmm6                # words 32..63
        vpaddw  zmm6, zmm6, zmm6                # 64
        mov     rdx, r11
        xor     ecx, ecx
        mov     r9, -1
        # Pass 1: positions of all separators (non-digits) as words, two vpcompressw
        # into registers per 64 bytes, then plain stores.
.Lp1:
        vmovdqu8 zmm0, [r14 + rcx]
        vpsubb  zmm0, zmm0, zmm20
        vpcmpub k1, zmm0, zmm21, 6              # not a digit
        mov     rax, r8
        sub     rax, rcx
        bzhi    rsi, r9, rax                    # bytes still in the text (bzhi reads
        cmp     rax, 64                         #  only the low 8 index bits: clamp)
        cmovae  rsi, r9
        kmovq   k2, rsi
        kandq   k1, k1, k2
        kshiftrq k2, k1, 32
        vpcompressw zmm0{k1}{z}, zmm4
        vpcompressw zmm1{k2}{z}, zmm5
        kmovq   rax, k1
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
        jb      .Lp1
        sub     rdx, r11
        shr     rdx, 1                          # separators = numbers
        mov     [rsp + 144], rdx

        # Pass 2: 16 numbers per step.  Number k ends at separator k and starts after
        # separator k-1; with at most 4 digits, 16 numbers lie in the 128 bytes after
        # separator -1 of the step, so one vpermi2b gathers each number's 4 bytes
        # (zero above its length) into a dword, vpmaddubsw/vpmaddwd turn them into the
        # ID, and a second vpermi2b fetches the separators: '-' marks a line's light A.
        # A prefix max over lanes finds each number's A (carried across steps) and its
        # position in A's list; vpcompressd keeps the list entries (the wires).
        mov     r12, [r15 + H_EDGEOFF]
        add     r12, r15                        # wires: B | A << 16
        mov     r13, [r15 + H_SLOTOFF]
        add     r13, r15                        # wires: position in A's list
        vpbroadcastw ymm22, word ptr [rip + .Lw1]
        vpbroadcastw ymm23, word ptr [rip + .Lw4]
        vmovdqa64 zmm24, [rip + .Lgidx]         # byte 4k+b <- byte k
        vmovdqa64 zmm25, [rip + .Lglen]         # byte 4k+b <- byte 16+k
        vpbroadcastd zmm26, [rip + .Lbm4]       # bytes b - 4
        vpbroadcastd zmm27, [rip + .L3mb]       # bytes 3 - b
        vpbroadcastd zmm28, [rip + .Lmadd1]     # bytes 10, 1, 10, 1
        vpbroadcastd zmm29, [rip + .Lmadd2]     # words 100, 1
        vmovdqa64 zmm30, [rip + .Lidx16m1]      # dwords k - 1
        vpbroadcastd zmm31, [rip + .Lneg]       # -1000: prefix max fill
        vpbroadcastb xmm19, byte ptr [rip + .Lcdash]
        vpbroadcastd zmm18, [rip + .Lfifteen]
        vpbroadcastd zmm17, [rip + .Lm16]       # -16
        vpxord  zmm16, zmm16, zmm16             # largest ID
        vpternlogd zmm15, zmm15, zmm15, 0xff    # carry: A = 0, V = -1 (no list yet)
        vpxord  zmm14, zmm14, zmm14
        vpxord  zmm13, zmm13, zmm13
        xor     ebx, ebx                        # wires so far
        xor     ecx, ecx                        # number index
.Lp2:
        mov     rax, [rsp + 144]
        sub     rax, rcx                        # numbers left
        mov     esi, 0xffff
        bzhi    edi, esi, eax
        cmp     rax, 16
        cmovae  edi, esi
        kmovw   k7, edi                         # real lanes
        vmovdqu ymm1, [r11 + rcx*2]             # end_k
        vmovdqu ymm2, [r11 + rcx*2 - 2]
        vpaddw  ymm2, ymm2, ymm22               # start_k
        vpsubw  ymm3, ymm1, ymm2                # len_k
        vpcmpuw k1{k7}, ymm3, ymm23, 6          # more than 4 digits
        vptestnmw k2{k7}, ymm3, ymm3            # or none
        kortestw k1, k2
        jnz     .Lslow_parse
        movzx   eax, word ptr [r11 + rcx*2 - 2]
        inc     eax
        movzx   eax, ax                         # w = start of the step's first number
        vpbroadcastw ymm2, eax
        vpsubw  ymm1, ymm1, ymm2                # end_k - w
        vinserti64x4 zmm1, zmm1, ymm3, 1
        vpmovwb ymm1, zmm1                      # bytes: 0..15 end_k - w, 16..31 len_k
        vpermb  zmm2, zmm24, zmm1
        vpaddb  zmm2, zmm2, zmm26               # gather index end_k - 4 + b
        vpermb  zmm3, zmm25, zmm1
        vpcmpub k1, zmm3, zmm27, 6              # digit iff len_k > 3 - b
        vmovdqu8 zmm8, [r14 + rax]
        vmovdqu8 zmm9, [r14 + rax + 64]
        vpermi2b zmm2{k1}{z}, zmm8, zmm9        # the numbers, right aligned in dwords
        vpermi2b zmm1, zmm8, zmm9               # bytes 0..15: the separators
        vpsubb  zmm2{k1}{z}, zmm2, zmm20
        vpmaddubsw zmm2, zmm2, zmm28
        vpmaddwd zmm2, zmm2, zmm29              # IDs
        vpmaxud zmm16{k7}, zmm16, zmm2
        vpcmpeqb k2{k7}, xmm1, xmm19            # heads: the number before a '-'
        kandnw  k3, k2, k7                      # list entries (wires)
        vmovdqa32 zmm0, zmm31
        vmovdqa32 zmm0{k2}, [rip + .Lidx16]     # k for a head, -1000 otherwise
        valignd zmm1, zmm0, zmm31, 15           # prefix max: the last head <= k
        vpmaxsd zmm0, zmm0, zmm1
        valignd zmm1, zmm0, zmm31, 14
        vpmaxsd zmm0, zmm0, zmm1
        valignd zmm1, zmm0, zmm31, 12
        vpmaxsd zmm0, zmm0, zmm1
        valignd zmm1, zmm0, zmm31, 8
        vpmaxsd zmm0, zmm0, zmm1
        vpmaxsd zmm1, zmm0, zmm15               # none yet: the carried -1 - (entries so far)
        vpermd  zmm5, zmm18, zmm0               # next carries (no chain through them):
        vpcmpd  k4, zmm5, zmm13, 5              #   if this step has a head,
        vpermd  zmm6, zmm5, zmm2                #   A = its last head
        vpaddd  zmm15, zmm5, zmm17              #   and V = last head - 16, at least -16
        vpmaxsd zmm15, zmm15, zmm17
        vmovdqa64 zmm0, zmm1
        vpermi2d zmm0, zmm2, zmm14              # A_k (index < 0: the carried A)
        vmovdqa32 zmm14{k4}, zmm6
        vpsubd  zmm1, zmm30, zmm1               # position in A's list: k - V_k - 1
        vpslld  zmm3, zmm0, 16
        vpord   zmm3, zmm3, zmm2                # B | A << 16
        vpmovdb xmm1, zmm1
        vpcompressd zmm3{k3}{z}, zmm3
        vpcompressb xmm1{k3}{z}, xmm1
        vmovdqu32 [r12 + rbx*4], zmm3
        vmovdqu8 [r13 + rbx], xmm1
        kmovw   eax, k3
        popcnt  eax, eax
        add     rbx, rax
        add     rcx, 16
        cmp     rcx, [rsp + 144]
        jb      .Lp2

        vextracti64x4 ymm0, zmm16, 1            # largest ID
        vpmaxud ymm0, ymm0, ymm16
        vextracti128 xmm1, ymm0, 1
        vpmaxud xmm0, xmm0, xmm1
        vpshufd xmm1, xmm0, 0x4e
        vpmaxud xmm0, xmm0, xmm1
        vpshufd xmm1, xmm0, 0xb1
        vpmaxud xmm0, xmm0, xmm1
        vmovd   r10d, xmm0
        vzeroupper
        mov     [rsp + 120], rbx                # the wire check below: wires = this
        mov     qword ptr [rsp + 128], 0
        mov     dword ptr [rsp + 136], 0

        # The records, one wire at a time: B gets A in slot (wires & 3), A gets B in
        # slot 4 + k, both gain (ID | 1 << 24).
        xor     ecx, ecx
        test    rbx, rbx
        jz      .Lparse_done
.Lwire:
        mov     eax, [r12 + rcx*4]
        movzx   edi, byte ptr [r13 + rcx]
        movzx   edx, ax                         # B
        shr     eax, 16                         # A
        lea     rsi, [rdx + rdx*2]
        lea     rsi, [r15 + rsi*8 + NODE]
        lea     r9, [rax + rax*2]
        lea     r9, [r15 + r9*8 + NODE]
        movzx   r8d, byte ptr [rsi + R_DEG]
        and     r8d, 3
        mov     word ptr [rsi + r8*2], ax       # B: adj[wires & 3] = A
        add     eax, 0x1000000
        add     [rsi + R_SUM], eax              # B: sum += A, wires++
        mov     word ptr [r9 + rdi*2 + 8], dx   # A: adj[4 + k] = B
        add     edx, 0x1000000
        add     [r9 + R_SUM], edx               # A: sum += B, wires++
        inc     rcx
        cmp     rcx, rbx
        jb      .Lwire
        jmp     .Lparse_done

.Lslow_parse:
        # ---- parse, scalar ----
        # r14 text  r12 chunk base  rbx separator mask  rbp start of the current number
        # r10d largest ID.  The line's light A: r11d its ID, rdi its record, r8d its
        # dword as it was at the '-', r13d what this line has added to it so far (the
        # IDs listed, and their count in the top byte).  A's record is written as
        # r8d + r13d after every number: a plain store, no read-modify-write chain.
        lea     r14, [r15 + TEXT]
        mov     rax, [r15 + H_N]
        mov     [rsp + 144], rax                # n
        xor     r12d, r12d
        xor     ebp, ebp
        xor     r10d, r10d
        xor     r11d, r11d
        mov     rdi, r15                        # A = light 0, which does not exist
        xor     r8d, r8d
        xor     r13d, r13d
        vpbroadcastb ymm13, byte ptr [rip + .Lcnl]
        vpbroadcastb ymm14, byte ptr [rip + .Lc30]
        vpbroadcastb ymm15, byte ptr [rip + .Lc9]
.Lchunk:
        cmp     r12, [rsp + 144]
        jae     .Lparse_done_v
        vmovdqu ymm0, [r14 + r12]
        vmovdqu ymm1, [r14 + r12 + 32]
        vpsubb  ymm0, ymm0, ymm14               # c - '0'
        vpsubb  ymm1, ymm1, ymm14
        vpcmpeqb ymm2, ymm0, ymm13              # newlines
        vpcmpeqb ymm3, ymm1, ymm13
        vpmaxub ymm0, ymm0, ymm15               # == 9 iff digit
        vpmaxub ymm1, ymm1, ymm15
        vpcmpeqb ymm0, ymm0, ymm15
        vpcmpeqb ymm1, ymm1, ymm15
        vpmovmskb ebx, ymm0
        vpmovmskb eax, ymm1
        shl     rax, 32
        or      rbx, rax
        not     rbx                             # separators
        vpmovmskb ecx, ymm2
        vpmovmskb eax, ymm3
        shl     rax, 32
        or      rax, rcx                        # newlines
        mov     rcx, [rsp + 144]
        sub     rcx, r12                        # bytes left in the text
        cmp     rcx, 64
        jae     .Lfull
        bzhi    rbx, rbx, rcx                   # ignore the slack past the end
        bzhi    rax, rax, rcx
.Lfull:
        popcnt  rax, rax
        add     [rsp + 128], rax
        popcnt  rax, rbx
        add     [rsp + 120], rax
        test    rbx, rbx
        jz      .Lnext_chunk
.Lsep:
        tzcnt   rax, rbx
        add     rax, r12                        # s: position of the separator
        mov     edx, [r14 + rax - 4]            # the four bytes before it
        mov     ecx, eax
        sub     ecx, ebp                        # digits in front of it
        lea     rbp, [rax + 1]                  # the next number starts after it
        movzx   eax, byte ptr [r14 + rax]       # the separator itself
        jz      .Lempty                         # no digits: "ID-\n" or a stray separator
        cmp     ecx, 4
        ja      .Llong_id
        # 1..4 digits: the low nibbles are the digit values, left aligned in a dword
        # when read as 'the four bytes before s'.  pext packs them to 16 bits, the mask
        # drops the bytes that are not part of the number, pdep spreads one digit per
        # 16 bits and a single multiply by (1000, 100, 10, 1) sums them in the top word.
        pext    edx, edx, [rip + .Lm0f]
        and     edx, [rsp + 80 + rcx*4]
        pdep    rdx, rdx, [rip + .Lm000f]
        imul    rdx, [rip + .Lmul]
        shr     rdx, 48
.Lhave_id:                                      # edx = ID, eax = separator
        cmp     r10d, edx
        cmovb   r10d, edx                       # largest ID, bounds the corner search
        lea     rsi, [rdx + rdx*2]
        lea     rsi, [r15 + rsi*8]              # B: the record of this number
        mov     ecx, [rsi + NODE + R_SUM]       # B's sum | wires << 24
        movzx   r9d, byte ptr [rsi + NODE + R_DEG]
        and     r9d, 3                          # B's free slot
        cmp     eax, 45                         # '-': B owns the line from here on
        lea     eax, [r11 + 0x1000000]          # B gains A and a wire ...
        cmove   eax, [rsp + 72]                 #   ... or nothing after '-', when also
        cmove   rdi, rsi                        #   B's own record becomes A's,
        cmove   r8d, ecx                        #   its dword the base of what A stores,
        cmove   r13d, [rsp + 72]                #   its list is empty so far,
        cmove   r11d, edx                       #   and A is B
        lea     edx, [rdx + 0x1000000]          # A gains B and a wire (or nothing)
        cmove   edx, [rsp + 72]
        mov     word ptr [rsi + r9*2 + NODE], ax        # B: adj[wires & 3] = A
        add     eax, ecx
        mov     [rsi + NODE + R_SUM], eax               # B: sum += A, wires++
        mov     r9d, r13d
        shr     r9d, 24                                 # wires in A's list so far
        add     r13d, edx
        mov     word ptr [rdi + r9*2 + NODE + 8], dx    # A: adj[4 + k] = B
        lea     ecx, [r8 + r13]
        mov     [rdi + NODE + R_SUM], ecx               # A: base + its list so far
.Lsep_next:
        blsr    rbx, rbx
        jnz     .Lsep
.Lnext_chunk:
        add     r12, 64
        jmp     .Lchunk
.Lempty:
        inc     dword ptr [rsp + 136]
        jmp     .Lsep_next
.Llong_id:                                      # 5..8 digits: a SWAR fold on a qword
        cmp     ecx, 8
        ja      .Lerr_id
        lea     rsi, [rbp - 1]
        sub     rsi, rcx                        # start of the number
        mov     rdx, [r14 + rsi]
        sub     rdx, [rip + .Lq30x8]
        neg     ecx
        lea     ecx, [rcx*8 + 64]               # (8 - len) * 8: left align
        shlx    rdx, rdx, rcx
        mov     rsi, rdx
        shr     rsi, 8
        imul    rdx, rdx, 10
        add     rdx, rsi
        and     rdx, [rip + .Lqm8]
        mov     rsi, rdx
        shr     rsi, 16
        imul    rdx, rdx, 100
        add     rdx, rsi
        and     rdx, [rip + .Lqm16]
        mov     rsi, rdx
        shr     rsi, 32
        imul    edx, edx, 10000
        add     edx, esi
        cmp     edx, 65536
        jb      .Lhave_id
        jmp     .Lerr_id
.Lparse_done_v:
        vzeroupper
.Lparse_done:

        # ---- grid recovery ----
        lea     r8, [r15 + NODE]
        mov     ecx, 1                          # c0: the lowest ID with two wires
.Lfind_c0:
        cmp     ecx, r10d
        ja      .Lerr_corner
        lea     rax, [rcx + rcx*2]
        cmp     byte ptr [r8 + rax*8 + R_DEG], 2
        je      .Lgot_c0
        inc     ecx
        jmp     .Lfind_c0
.Lgot_c0:
        # row 0: walk the boundary from c0 (ecx) to the next corner.  edx = previous
        # light, esi = i, rdi = &grid(0,0), r12d = wires of all placed lights
        lea     rdi, [r15 + GRID + (STRIDE + 1) * 2]
        xor     edx, edx
        xor     esi, esi
        xor     r12d, r12d
.Lwalk:
        mov     word ptr [rdi + rsi*2], cx      # grid(i,0) = cx
        lea     rax, [rcx + rcx*2]
        lea     rax, [r8 + rax*8]               # record of cx
        cmp     dword ptr [rax + R_CI], 0       # placed before?
        jne     .Lerr_shape
        lea     r11d, [rsi + 0x10000]
        mov     [rax + R_CI], r11d              # (i, 0)
        movzx   r11d, byte ptr [rax + R_DEG]
        add     r12d, r11d
        test    esi, esi
        jz      .Lwalk_pick
        cmp     r11d, 2
        je      .Lwalk_end
.Lwalk_pick:
        xor     ebx, ebx                        # slot
.Lwalk_slot:
        movzx   r9d, word ptr [rax + rbx*2]
        test    r9d, r9d
        jz      .Lwalk_next_slot
        cmp     r9d, edx                        # not where we came from
        je      .Lwalk_next_slot
        lea     r11, [r9 + r9*2]
        cmp     byte ptr [r8 + r11*8 + R_DEG], 3        # on the boundary
        jbe     .Lwalk_found
.Lwalk_next_slot:
        inc     ebx
        cmp     ebx, 8
        jb      .Lwalk_slot
        jmp     .Lerr_shape
.Lwalk_found:
        mov     edx, ecx
        mov     ecx, r9d
        inc     esi
        cmp     esi, 127
        ja      .Lerr_shape
        jmp     .Lwalk
.Lwalk_end:
        lea     r9d, [rsi + 1]                  # n

        # rows 1..n-1:  grid(i,j) = sum(grid(i,j-1)) - grid(i-1,j-1) - grid(i+1,j-1) - grid(i,j-2)
        # 16 cells at a time: vpgatherdd fetches the sums of the row above, three
        # vpmovzxwd loads its neighbours; then a scalar pass marks each new cell placed
        # (it must not be placed before) and adds up its wires.
        # rdi = &grid(0, j-1), ebx = j, esi = i
        vpbroadcastd zmm31, [rip + .Lsum24]
        vpbroadcastd zmm30, [rip + .Lone32]
        vpbroadcastd zmm29, [rip + .Lid_lim]
        mov     r11d, 0xffff
        mov     ebx, 1
.Lrow:
        xor     esi, esi
.Lvblk:
        mov     eax, r9d
        sub     eax, esi                        # cells left in this row
        bzhi    ecx, r11d, eax
        cmp     eax, 16
        cmovae  ecx, r11d
        kmovw   k2, ecx
        kmovw   k1, ecx
        vpmovzxwd zmm1, [rdi + rsi*2]           # the lights above
        vpaddd  zmm2, zmm1, zmm1
        vpaddd  zmm2, zmm2, zmm1                # record index * 3 (24 = 3 * 8 bytes)
        vpxord  zmm3, zmm3, zmm3
        vpgatherdd zmm3{k1}, [r8 + zmm2*8 + R_SUM]
        vpandd  zmm3, zmm3, zmm31               # sum of their neighbours
        vpmovzxwd zmm4, [rdi + rsi*2 - 2]
        vpsubd  zmm3, zmm3, zmm4
        vpmovzxwd zmm4, [rdi + rsi*2 + 2]
        vpsubd  zmm3, zmm3, zmm4
        vpmovzxwd zmm4, [rdi + rsi*2 - STRIDE * 2]
        vpsubd  zmm3, zmm3, zmm4
        vpsubd  zmm4, zmm3, zmm30
        vpcmpud k3{k2}, zmm4, zmm29, 5          # a light, 1..65535?
        kortestw k3, k3
        jnz     .Lerr_shape
        vpmovdw ymm4{k2}{z}, zmm3               # zero past the row: the border stays 0
        vmovdqu [rdi + rsi*2 + STRIDE * 2], ymm4        # (a plain store forwards to loads)
        add     esi, 16
        cmp     esi, r9d
        jb      .Lvblk
        xor     esi, esi
        mov     edx, ebx
        shl     edx, 8
        or      edx, 0x10000                    # j << 8 | placed, for the packed (i, j)
.Lcell:
        movzx   eax, word ptr [rdi + rsi*2 + STRIDE * 2]
        lea     rax, [rax + rax*2]
        lea     rax, [r8 + rax*8]
        cmp     dword ptr [rax + R_CI], 0       # placed before?
        jne     .Lerr_shape
        lea     ecx, [rsi + rdx]
        mov     [rax + R_CI], ecx               # (i, j)
        movzx   ecx, byte ptr [rax + R_DEG]
        add     r12d, ecx
        inc     esi
        cmp     esi, r9d
        jb      .Lcell
        add     rdi, STRIDE * 2
        inc     ebx
        cmp     ebx, r9d
        jb      .Lrow
        # every wire parsed must have both ends in the grid
        mov     rax, [rsp + 120]                # separators
        sub     rax, [rsp + 128]                # - newlines
        mov     ecx, [rsp + 136]
        sub     rax, rcx                        # - empty numbers = wires
        add     rax, rax
        cmp     rax, r12
        jne     .Lerr_shape
        mov     [r15 + H_PREVN], r9d
        mov     [r15 + H_PREVMAX], r10d
        mov     dword ptr [r15 + H_DIRTY], 0

        # ---- part 1: the centre, grid(m,m) with m = (n-1)/2 ----
        mov     eax, r9d
        dec     eax
        shr     eax, 1
        imul    ecx, eax, STRIDE
        add     ecx, eax
        movzx   eax, word ptr [r15 + rcx*2 + GRID + (STRIDE + 1) * 2]
        mov     rdi, [rsp]
        mov     [rdi], rax

        # ---- part 2 ----
        mov     r12, [rsp + 16]                 # params
        mov     edi, [r12]                      # query
        call    .Lcoord
        test    ecx, ecx
        jz      .Lerr_anchor
        mov     [rsp + 24], eax
        mov     [rsp + 28], edx
        mov     edi, 1
        call    .Lcoord
        test    ecx, ecx
        jz      .Lerr_anchor
        mov     [rsp + 32], eax
        mov     [rsp + 36], edx
        mov     edi, 2
        call    .Lcoord
        test    ecx, ecx
        jz      .Lerr_anchor
        mov     [rsp + 40], eax
        mov     [rsp + 44], edx
        mov     edi, 3
        call    .Lcoord
        test    ecx, ecx
        jz      .Lerr_anchor
        mov     [rsp + 48], eax
        mov     [rsp + 52], edx

        lea     r9, [rip + .Lsyms]
        mov     dword ptr [rsp + 56], 0
        xor     ebx, ebx                        # symmetry 0..7
.Lsym:
        movsx   eax, byte ptr [r9 + rbx*4]      # x = ox + a*i + b*j
        movsx   edx, byte ptr [r9 + rbx*4 + 1]
        movsx   esi, byte ptr [r9 + rbx*4 + 2]  # y = oy + c*i + d*j
        movsx   edi, byte ptr [r9 + rbx*4 + 3]
        xor     r10d, r10d
        xor     r11d, r11d
        lea     rcx, [rsp + 32]                 # light 1 fixes the offset
        call    .Lmap
        mov     r10d, [r12 + 4]
        sub     r10d, ecx                       # ox
        mov     r11d, [r12 + 8]
        sub     r11d, ebp                       # oy
        lea     rcx, [rsp + 40]                 # light 2 must land where it belongs
        call    .Lmap
        cmp     ecx, [r12 + 12]
        jne     .Lsym_next
        cmp     ebp, [r12 + 16]
        jne     .Lsym_next
        lea     rcx, [rsp + 48]                 # and light 3
        call    .Lmap
        cmp     ecx, [r12 + 20]
        jne     .Lsym_next
        cmp     ebp, [r12 + 24]
        jne     .Lsym_next
        lea     rcx, [rsp + 24]                 # the query
        call    .Lmap
        imul    ecx, ecx, 100
        add     ecx, ebp                        # x*100 + y
        cmp     dword ptr [rsp + 56], 0
        je      .Lsym_first
        cmp     ecx, [rsp + 60]
        jne     .Lerr_ambig
        jmp     .Lsym_next
.Lsym_first:
        mov     dword ptr [rsp + 56], 1
        mov     [rsp + 60], ecx
.Lsym_next:
        inc     ebx
        cmp     ebx, 8
        jb      .Lsym
        cmp     dword ptr [rsp + 56], 0
        je      .Lerr_nofit
        movsxd  rax, dword ptr [rsp + 60]
        mov     rdi, [rsp + 8]
        mov     [rdi], rax
        xor     eax, eax
.Lret:
        vzeroupper
        add     rsp, 152
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.Lerr_id:     mov eax, 1
              jmp .Lret
.Lerr_corner: mov eax, 2
              jmp .Lret
.Lerr_shape:  mov eax, 3
              jmp .Lret
.Lerr_anchor: mov eax, 4
              jmp .Lret
.Lerr_nofit:  mov eax, 5
              jmp .Lret
.Lerr_ambig:  mov eax, 6
              jmp .Lret
        .size   day06_solve_with, .-day06_solve_with

# (eax, edx) = grid (i, j) of light edi; ecx = 0 if it is not in the grid.  r8 = records.
.Lcoord:
        xor     ecx, ecx
        cmp     edi, 65535
        ja      .Lcoord_ret
        lea     rcx, [rdi + rdi*2]
        movzx   eax, byte ptr [r8 + rcx*8 + R_CI]
        movzx   edx, byte ptr [r8 + rcx*8 + R_CJ]
        movzx   ecx, byte ptr [r8 + rcx*8 + R_PLACED]
.Lcoord_ret:
        ret

# rcx -> {i, j} dwords; (eax, edx, esi, edi) = (a, b, c, d); (r10d, r11d) = (ox, oy).
# Returns ecx = ox + a*i + b*j, ebp = oy + c*i + d*j.  Clobbers r13d, r14d.
.Lmap:
        mov     r13d, [rcx]
        mov     r14d, [rcx + 4]
        mov     ecx, r13d
        imul    ecx, eax
        mov     ebp, r14d
        imul    ebp, edx
        add     ecx, ebp
        add     ecx, r10d
        imul    r14d, edi
        imul    r13d, esi
        lea     ebp, [r13 + r14]
        add     ebp, r11d
        ret


        .globl  day06_free
        .type   day06_free, @function
# void day06_free(void *h)
day06_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day06_free, .-day06_free


        .section .rodata
        .p2align 3
.Lq30x8:  .quad 0x3030303030303030
.Lqm8:    .quad 0x00ff00ff00ff00ff
.Lqm16:   .quad 0x0000ffff0000ffff
.Lm000f:  .quad 0x000f000f000f000f
.Lmul:    .quad (1000 << 48) + (100 << 32) + (10 << 16) + 1
.Lm0f:    .int  0x0f0f0f0f
.Lpuzzle_params:                                # query, then where lights 1, 2, 3 go
        .int    2026, 47, 30, 29, 59, 56, 35
.Lsyms:                                         # the 8 signed permutation matrices a,b,c,d
        .byte    1,  0,  0,  1
        .byte   -1,  0,  0,  1
        .byte    1,  0,  0, -1
        .byte   -1,  0,  0, -1
        .byte    0,  1,  1,  0
        .byte    0, -1,  1,  0
        .byte    0,  1, -1,  0
        .byte    0, -1, -1,  0
        .p2align 6
.Lwidx0:
        .word   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .word   16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
.Lgidx:
        .irp    k, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .byte   \k, \k, \k, \k
        .endr
.Lglen:
        .irp    k, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .byte   \k, \k, \k, \k
        .endr
.Lidx16:
        .int    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
.Lidx16m1:
        .int    -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14
.Lbm4:    .byte -4, -3, -2, -1
.L3mb:    .byte 3, 2, 1, 0
.Lmadd1:  .byte 10, 1, 10, 1
.Lmadd2:  .word 100, 1
.Lneg:    .int  -1000
.Lsum24:  .int  0xffffff
.Lone32:  .int  1
.Lid_lim: .int  65535
.Lfifteen: .int 15
.Lm16:    .int  -16
.Lw32:    .word 32
.Lw1:     .word 1
.Lw4:     .word 4
.Lcdash:  .byte 45
.Lc30:    .byte 0x30
.Lc9:     .byte 9
.Lcnl:    .byte 10 - 0x30                       # '\n' after the '0' subtraction

        .section .note.GNU-stack,"",@progbits
