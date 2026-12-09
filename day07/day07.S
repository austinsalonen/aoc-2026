# day07.S -- AoC 2026 day 7 "Lava Flows", x86-64 AVX2 + BMI1/BMI2 + FMA, no libc.
#
# Exports the aoc.h contract: day07_load / day07_solve / day07_free, plus
#   int day07_solve_named(void *h, int64_t *p1, int64_t *p2, const char *n1, const char *n2)
# which locates two named places; day07_solve asks for SHOVEL (part 1) and X (part 2).
# Each answer is reported as x * 100000 + y (10185,13797 -> 1018513797).
#
# The input is one relation per line, three kinds, names of 1..8 capital letters:
#   "A is at 123,456"            A = (123, 456)
#   "B is +17,-161 from A"       B = A + (17, -161)
#   "C is between A and B"       2C = A + B
# Most lines are unrelated to the two places asked for, some names are defined twice,
# and the chain under X is not something forward evaluation can reach: it ends in
# names that are never placed.  Every line is nonetheless a pair of linear equations,
# and taken together they do determine X.  So the solve is linear algebra, arranged
# so that almost all of it is free:
#
# 1. Names are interned into an open-addressing table of 2048 slots keyed by the
#    name's bytes (one 8-byte load, letters classified with vpminub/vpcmpeqb, bzhi to
#    keep the name).  The slot index is the name's id and indexes every other table.
# 2. "at" and "from" lines are exact offsets between two names (the origin is a 2049th
#    name).  They go into a union-find whose members carry their offset from the class
#    representative, so after one pass every name is "rep + (dx, dy)" and all 300-odd
#    of these lines are gone.  A class containing the origin is fully known.
# 3. "between" lines become rows of a sparse matrix over the class representatives:
#    2*rep(C) - rep(A) - rep(B) = known offsets.  A row is a vector of doubles indexed
#    by column (one column per class that occurs, two more for the right-hand sides x
#    and y) plus a 1024-bit occupancy map; each column has the map of the rows holding
#    it.  Only occupied entries are ever read, so the matrix itself is never cleared.
#    Gaussian elimination walks the columns in order: the first row holding column v is
#    the pivot, every other row holding v gets  row -= (row[v] / pivot[v]) * pivot  over
#    the pivot's occupied columns (a tzcnt walk of its map, one scalar FMA each), and
#    the pivot row is retired from the column maps.  In this input a column never
#    occurs in more than five live rows and rows never exceed 15 entries, so the whole
#    elimination is about 400 row operations of a dozen entries each; a dense
#    vfnmadd231pd sweep of the 480 columns per row operation was five times slower.
# 4. The target's column is the one column never eliminated, so when the walk is done
#    any surviving row holding it reads  coef * rep(T) = rhs.  The target's own offset
#    inside its class is added and the result rounded to the nearest integer (it must be
#    within 1e-3 of one).  If no row survives the input does not determine the target.
#    A target whose class contains the origin skips the matrix entirely.
# The elimination runs once per target over a fresh copy of the rows (the matrix is
# small enough that rebuilding it costs less than keeping two targets' columns alive).
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]        n        qword, bytes of text (a trailing newline is added if missing)
#   [8]        maplen   qword
#   [16]       maxrows  qword, between-lines the row area can hold (<= 1024)
#   [24]       rows     qword, offset of the row area
#   [0x1000]   keys     2048 qwords, the name in each slot (0 = empty)
#   [0x5000]   parent   2049 dwords, union-find parent slot (2048 = the origin)
#   [0x8000]   offx     2049 dwords, offset from the parent
#   [0xB000]   offy
#   [0xE000]   colmap   2049 dwords, column + 1 of a class representative, 0 = none
#   [0x11000]  colbits  1024 x 128 bytes, the rows holding each column
#   [0x31000]  rowbits  1024 x 128 bytes, the columns held by each row
#   [0x51000]  bet      1024 x 16 bytes, the (C, A, B) slot triple of each between-line
#   [0x55000]  text     n bytes, followed by >= 64 zero bytes
#   [rows]     maxrows rows of up to 1024 doubles
#
# Error codes from solve: 1 a line does not parse, 2 more than 2048 names, 3 two lines
#   contradict each other (an "at"/"from" cycle that does not close), 4 too many
#   between-lines or classes for the tables, 5 a target name is not in the input, 6 the
#   input does not determine a target, 7 a target's coordinates are not integers.

        .set    H_N,        0
        .set    H_MAPLEN,   8
        .set    H_MAXROWS,  16
        .set    H_ROWS,     24
        .set    KEYS,       0x1000
        .set    PARENT,     0x5000
        .set    OFFX,       0x8000
        .set    OFFY,       0xB000
        .set    COLMAP,     0xE000
        .set    COLBITS,    0x11000
        .set    ROWBITS,    0x31000
        .set    BET,        0x51000
        .set    TEXT,       0x55000
        .set    ORIGIN,     2048                # the slot that stands for (0, 0)
        .set    MAXROWS,    1024
        .set    MAXCOLS,    1024                # including the two right-hand sides

        # solve's frame, addressed from rbp
        .set    F_P1,       0                   # int64 *part1
        .set    F_P2,       8                   # int64 *part2
        .set    F_NAME1,    16                  # const char *
        .set    F_NAME2,    24
        .set    F_GR,       32                  # dword: representative of the origin's class
        .set    F_GOX,      36                  # the origin's offset from it
        .set    F_GOY,      40
        .set    F_C,        44                  # dword: columns in use (classes in rows)
        .set    F_W,        48                  # dword: row width in doubles, multiple of 4
        .set    F_DX,       52                  # union: pos(b) = pos(a) + (dx, dy)
        .set    F_DY,       56
        .set    F_RA,       60                  # union: find(a)
        .set    F_OAX,      64
        .set    F_OAY,      68
        .set    F_B,        72                  # union: b
        .set    F_RHSX,     76                  # dword: a row's right-hand side while built
        .set    F_RHSY,     80
        .set    F_REP1,     84                  # dword: target 1's representative
        .set    F_REP2,     88
        .set    F_TC1,      92                  # dword: target 1's column, -1 if its class is grounded
        .set    F_TC2,      96
        .set    F_TO1X,     100                 # target 1's offset from its representative
        .set    F_TO1Y,     104
        .set    F_TO2X,     108
        .set    F_TO2Y,     112
        .set    F_ROWS,     120                 # qword: row area
        .set    F_STRIDE,   128                 # qword: W * 8
        .set    F_W0,       136                 # qword: bits of colbits[v] still to visit
        .set    F_ROWI,     144                 # qword: the row being reduced
        .set    F_ROWP,     152                 # qword: the pivot row
        .set    F_A2,       160                 # doubles: target 2's pivot row, a2*rep1 + b2*rep2 = r2
        .set    F_B2,       168
        .set    F_R2X,      176
        .set    F_R2Y,      184
        .set    F_PRX,      192                 # doubles: position of the primary representative
        .set    F_PRY,      200
        .set    F_NAMEBUF,  208                 # 16 bytes: a target's name, zero padded
        .set    F_SNAP,     224                 # 128 bytes: copy of colbits[v]
        .set    F_SIZE,     360                 # keeps rsp 16-aligned after six pushes

        .intel_syntax noprefix
        .text

        .globl  day07_load
        .type   day07_load, @function
# void *day07_load(const char *path)
day07_load:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 160                        # struct stat, then rows_max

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
        and     r14, -4096                      # = offset of the row area
        mov     rax, r12                        # rows_max = min(size / 22 + 1, 1024):
        xor     edx, edx                        #   a between-line is at least 22 bytes
        mov     ecx, 22
        div     rcx
        inc     rax
        mov     ecx, MAXROWS
        cmp     rax, rcx
        cmova   rax, rcx
        mov     [rsp + 144], rax
        shl     rax, 13                         # 1024 doubles per row
        add     rax, r14                        # maplen
        mov     [rsp + 152], rax

        mov     rsi, rax
        mov     eax, 9                          # mmap(0, len, RW, PRIVATE|ANON|POPULATE, -1, 0)
        xor     edi, edi
        mov     edx, 3
        mov     r10d, 0x8022
        mov     r8, -1
        xor     r9d, r9d
        syscall
        cmp     rax, -4095
        jae     .Lfail_close
        mov     r15, rax                        # h
        mov     rax, [rsp + 152]
        mov     [r15 + H_MAPLEN], rax
        mov     [r15 + H_ROWS], r14
        mov     rax, [rsp + 144]
        mov     [r15 + H_MAXROWS], rax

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
        add     rsp, 160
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
        .size   day07_load, .-day07_load


        .globl  day07_solve
        .type   day07_solve, @function
# int day07_solve(void *h, int64_t *part1, int64_t *part2)
day07_solve:
        lea     rcx, [rip + .Lshovel]
        lea     r8, [rip + .Lx]
        # fall through
        .size   day07_solve, .-day07_solve

        .globl  day07_solve_named
        .type   day07_solve_named, @function
# int day07_solve_named(void *h, int64_t *part1, int64_t *part2, const char *n1, const char *n2)
day07_solve_named:
        push    rbx
        push    rbp
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, F_SIZE
        mov     rbp, rsp
        mov     [rbp + F_P1], rsi
        mov     [rbp + F_P2], rdx
        mov     [rbp + F_NAME1], rcx
        mov     [rbp + F_NAME2], r8
        mov     r15, rdi

        lea     rdi, [r15 + KEYS]               # empty the name table
        mov     ecx, 16384 / 32
        call    .Lzero
        mov     dword ptr [r15 + PARENT + ORIGIN*4], ORIGIN
        mov     dword ptr [r15 + OFFX + ORIGIN*4], 0
        mov     dword ptr [r15 + OFFY + ORIGIN*4], 0

        # ---- parse: intern names, union "at"/"from", list "between" ----
        xor     r12d, r12d                      # R, between-lines so far
        lea     r14, [r15 + TEXT]               # cursor
        mov     r13, [r15 + H_N]
        add     r13, r14                        # end of text
.Lline:
        cmp     r14, r13
        jae     .Lparsed
        call    .Lname                          # the line's name
        mov     ebx, eax
        cmp     dword ptr [r14], 0x20736920     # " is "
        jne     .Lerr_syntax
        movzx   eax, byte ptr [r14 + 4]
        cmp     al, 'a'
        je      .Lat
        cmp     al, 'b'
        je      .Lbetween
        cmp     al, '+'
        je      .Lfrom
        cmp     al, '-'
        jne     .Lerr_syntax
.Lfrom:                                         # "B is +17,-161 from A"
        add     r14, 4
        call    .Lsnum
        mov     [rbp + F_DX], eax
        cmp     byte ptr [r14], ','
        jne     .Lerr_syntax
        inc     r14
        call    .Lsnum
        mov     [rbp + F_DY], eax
        cmp     dword ptr [r14], 0x6f726620     # " fro"
        jne     .Lerr_syntax
        add     r14, 6
        call    .Lname                          # A
        cmp     byte ptr [r14], 10
        jne     .Lerr_syntax
        inc     r14
        mov     edi, eax                        # pos(B) = pos(A) + d
        mov     esi, ebx
        call    .Lunion
        jmp     .Lline
.Lat:                                           # "A is at 123,456"
        add     r14, 7
        call    .Lnum
        mov     [rbp + F_DX], eax
        cmp     byte ptr [r14], ','
        jne     .Lerr_syntax
        inc     r14
        call    .Lnum
        mov     [rbp + F_DY], eax
        cmp     byte ptr [r14], 10
        jne     .Lerr_syntax
        inc     r14
        mov     edi, ORIGIN                     # pos(A) = origin + (x, y)
        mov     esi, ebx
        call    .Lunion
        jmp     .Lline
.Lbetween:                                      # "C is between A and B"
        add     r14, 12
        call    .Lname
        mov     r9d, eax                        # A
        cmp     dword ptr [r14], 0x646e6120     # " and"
        jne     .Lerr_syntax
        add     r14, 5
        call    .Lname
        mov     r10d, eax                       # B
        cmp     byte ptr [r14], 10
        jne     .Lerr_syntax
        inc     r14
        cmp     r12, [r15 + H_MAXROWS]
        jae     .Lerr_size
        mov     rax, r12
        shl     rax, 4
        mov     [r15 + BET + rax], ebx
        mov     [r15 + BET + rax + 4], r9d
        mov     [r15 + BET + rax + 8], r10d
        inc     r12
        jmp     .Lline

.Lparsed:
        mov     edi, ORIGIN
        call    .Lfind
        mov     [rbp + F_GR], eax
        mov     [rbp + F_GOX], ecx
        mov     [rbp + F_GOY], edx

        mov     rdi, [rbp + F_NAME1]            # where the two targets sit in their classes
        call    .Llocate
        mov     [rbp + F_REP1], eax
        mov     [rbp + F_TO1X], ecx
        mov     [rbp + F_TO1Y], edx
        mov     rdi, [rbp + F_NAME2]
        call    .Llocate
        mov     [rbp + F_REP2], eax
        mov     [rbp + F_TO2X], ecx
        mov     [rbp + F_TO2Y], edx
        mov     dword ptr [rbp + F_TC1], -1
        mov     dword ptr [rbp + F_TC2], -1
        mov     ecx, [rbp + F_GR]
        cmp     [rbp + F_REP1], ecx
        jne     .Lsolve_matrix
        cmp     [rbp + F_REP2], ecx
        je      .Lsolve_results                 # both grounded: no matrix needed
.Lsolve_matrix:
        call    .Lbuild
        mov     ecx, [rbp + F_GR]
        mov     eax, [rbp + F_REP1]
        cmp     eax, ecx
        je      1f
        mov     eax, [r15 + COLMAP + rax*4]
        dec     eax                             # -1 if no between-line mentions the class
        mov     [rbp + F_TC1], eax
1:      mov     eax, [rbp + F_REP2]
        cmp     eax, ecx
        je      1f
        mov     eax, [r15 + COLMAP + rax*4]
        dec     eax
        mov     [rbp + F_TC2], eax
1:
        # ---- eliminate every column but the targets' ----
        xor     r13d, r13d                      # v
.Lelim_col:
        cmp     r13d, [rbp + F_C]
        jae     .Lelim_done
        cmp     r13d, [rbp + F_TC1]
        je      .Lelim_next
        cmp     r13d, [rbp + F_TC2]
        je      .Lelim_next
        call    .Lreduce
        test    ebx, ebx
        js      .Lelim_next                     # no live row holds v
        call    .Lretire
.Lelim_next:
        inc     r13d
        jmp     .Lelim_col
.Lelim_done:
        # The primary column is read off a surviving row.  With two distinct target
        # columns, the second is eliminated like any other first, but its pivot row
        # (by then an equation in the two targets only) is kept for back-substitution.
        mov     r13d, [rbp + F_TC1]
        mov     eax, [rbp + F_TC2]
        test    r13d, r13d
        jns     1f
        mov     r13d, eax                       # target 1 is grounded: target 2 is primary
        jmp     .Lprimary
1:      test    eax, eax
        js      .Lprimary                       # target 2 grounded
        cmp     eax, r13d
        je      .Lprimary                       # same class
        mov     r13d, eax
        call    .Lreduce
        test    ebx, ebx
        js      .Lerr_undet
        mov     rax, rbx
        imul    rax, [rbp + F_STRIDE]
        add     rax, [rbp + F_ROWS]
        mov     ecx, [rbp + F_TC2]
        vmovsd  xmm0, qword ptr [rax + rcx*8]
        vmovsd  qword ptr [rbp + F_B2], xmm0
        mov     ecx, [rbp + F_C]
        vmovsd  xmm0, qword ptr [rax + rcx*8]
        vmovsd  qword ptr [rbp + F_R2X], xmm0
        vmovsd  xmm0, qword ptr [rax + rcx*8 + 8]
        vmovsd  qword ptr [rbp + F_R2Y], xmm0
        mov     ecx, [rbp + F_TC1]
        mov     rdx, rbx
        shl     rdx, 7
        mov     esi, ecx
        shr     esi, 6
        add     rdx, r15
        mov     rdx, [rdx + ROWBITS + rsi*8]
        vxorpd  xmm0, xmm0, xmm0
        bt      rdx, rcx
        jnc     2f
        vmovsd  xmm0, qword ptr [rax + rcx*8]
2:      vmovsd  qword ptr [rbp + F_A2], xmm0
        call    .Lretire
        mov     r13d, [rbp + F_TC1]
.Lprimary:
        mov     rax, r13
        shl     rax, 7
        lea     rax, [r15 + COLBITS + rax]
        xor     ecx, ecx
.Lres_word:
        mov     rdx, [rax + rcx*8]
        test    rdx, rdx
        jnz     .Lres_row
        inc     ecx
        cmp     ecx, 16
        jb      .Lres_word
        jmp     .Lerr_undet
.Lres_row:
        tzcnt   rdx, rdx
        shl     rcx, 6
        add     rdx, rcx                        # a surviving row: coef * rep = rhs
        imul    rdx, [rbp + F_STRIDE]
        add     rdx, [rbp + F_ROWS]
        vmovsd  xmm1, qword ptr [rdx + r13*8]
        mov     eax, [rbp + F_C]
        vmovsd  xmm0, qword ptr [rdx + rax*8]
        vdivsd  xmm0, xmm0, xmm1
        vmovsd  qword ptr [rbp + F_PRX], xmm0
        vmovsd  xmm0, qword ptr [rdx + rax*8 + 8]
        vdivsd  xmm0, xmm0, xmm1
        vmovsd  qword ptr [rbp + F_PRY], xmm0

.Lsolve_results:
        mov     eax, [rbp + F_TC1]              # target 1: grounded, or the primary
        test    eax, eax
        js      1f
        vmovsd  xmm0, qword ptr [rbp + F_PRX]
        vmovsd  xmm1, qword ptr [rbp + F_PRY]
        jmp     2f
1:      vxorpd  xmm0, xmm0, xmm0
        vxorpd  xmm1, xmm1, xmm1
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_GOX]
        vsubsd  xmm0, xmm0, xmm2
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_GOY]
        vsubsd  xmm1, xmm1, xmm2
2:      vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_TO1X]
        vaddsd  xmm0, xmm0, xmm2
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_TO1Y]
        vaddsd  xmm1, xmm1, xmm2
        call    .Lround
        mov     rcx, [rbp + F_P1]
        mov     [rcx], rax

        mov     eax, [rbp + F_TC2]              # target 2: grounded, the primary, or back-solved
        test    eax, eax
        js      1f
        vmovsd  xmm0, qword ptr [rbp + F_PRX]
        vmovsd  xmm1, qword ptr [rbp + F_PRY]
        cmp     eax, r13d
        je      2f
        vmovsd  xmm2, qword ptr [rbp + F_A2]    # rep2 = (r2 - a2 * rep1) / b2
        vmovsd  xmm3, qword ptr [rbp + F_B2]
        vmulsd  xmm0, xmm0, xmm2
        vmulsd  xmm1, xmm1, xmm2
        vmovsd  xmm2, qword ptr [rbp + F_R2X]
        vsubsd  xmm0, xmm2, xmm0
        vdivsd  xmm0, xmm0, xmm3
        vmovsd  xmm2, qword ptr [rbp + F_R2Y]
        vsubsd  xmm1, xmm2, xmm1
        vdivsd  xmm1, xmm1, xmm3
        jmp     2f
1:      vxorpd  xmm0, xmm0, xmm0
        vxorpd  xmm1, xmm1, xmm1
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_GOX]
        vsubsd  xmm0, xmm0, xmm2
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_GOY]
        vsubsd  xmm1, xmm1, xmm2
2:      vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_TO2X]
        vaddsd  xmm0, xmm0, xmm2
        vcvtsi2sd xmm2, xmm2, dword ptr [rbp + F_TO2Y]
        vaddsd  xmm1, xmm1, xmm2
        call    .Lround
        mov     rcx, [rbp + F_P2]
        mov     [rcx], rax
        xor     eax, eax
.Lret:
        vzeroupper
        lea     rsp, [rbp + F_SIZE]             # also unwinds a subroutine's return address
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbp
        pop     rbx
        ret
.Lerr_syntax: mov eax, 1
              jmp .Lret
.Lerr_full:   mov eax, 2
              jmp .Lret
.Lerr_incons: mov eax, 3
              jmp .Lret
.Lerr_size:   mov eax, 4
              jmp .Lret
.Lerr_name:   mov eax, 5
              jmp .Lret
.Lerr_undet:  mov eax, 6
              jmp .Lret
.Lerr_nonint: mov eax, 7
              jmp .Lret

# ---------------------------------------------------------------- text helpers

# rax = the name at rsi as a key (its 1..8 bytes, zero padded), ecx = its length.
# The text has >= 64 zero bytes of slack, the name buffer 16, so the 8-byte load is safe.
.Lkey:
        vmovq   xmm0, qword ptr [rsi]
        vpsubb  xmm1, xmm0, xmmword ptr [rip + .LcA]
        vpminub xmm2, xmm1, xmmword ptr [rip + .Lc25]
        vpcmpeqb xmm2, xmm2, xmm1               # byte - 'A' <= 25: a capital letter
        vpmovmskb ecx, xmm2
        not     ecx
        or      ecx, 0x100                      # at most 8
        tzcnt   ecx, ecx                        # letters before the first non-letter
        lea     edx, [rcx*8]
        mov     rax, [rsi]
        bzhi    rax, rax, rdx                   # keep those bytes (64 keeps all)
        ret

# eax = slot of the name at the cursor r14, interning it if new; the cursor moves past it.
# Clobbers rax, rcx, rdx, rsi, xmm0-2.
.Lname:
        mov     rsi, r14
        call    .Lkey
        test    ecx, ecx
        jz      .Lerr_syntax
        add     r14, rcx
        mov     rdx, 0x9E3779B97F4A7C15
        imul    rdx, rax
        shr     rdx, 53                         # 11-bit hash
        mov     esi, 2048
.Lname_probe:
        cmp     [r15 + KEYS + rdx*8], rax
        je      .Lname_found
        cmp     qword ptr [r15 + KEYS + rdx*8], 0
        je      .Lname_new
        inc     edx
        and     edx, 2047
        dec     esi
        jnz     .Lname_probe
        jmp     .Lerr_full
.Lname_new:
        mov     [r15 + KEYS + rdx*8], rax
        mov     [r15 + PARENT + rdx*4], edx     # its own class, offset 0
        mov     dword ptr [r15 + OFFX + rdx*4], 0
        mov     dword ptr [r15 + OFFY + rdx*4], 0
.Lname_found:
        mov     eax, edx
        ret

# eax = slot of the name at rsi, which must already be known.  Clobbers like .Lname.
.Llookup:
        call    .Lkey
        test    ecx, ecx
        jz      .Lerr_name
        mov     rdx, 0x9E3779B97F4A7C15
        imul    rdx, rax
        shr     rdx, 53
        mov     esi, 2048
.Llookup_probe:
        cmp     [r15 + KEYS + rdx*8], rax
        je      .Llookup_found
        cmp     qword ptr [r15 + KEYS + rdx*8], 0
        je      .Lerr_name
        inc     edx
        and     edx, 2047
        dec     esi
        jnz     .Llookup_probe
        jmp     .Lerr_name
.Llookup_found:
        mov     eax, edx
        ret

# eax = the unsigned decimal number (1..8 digits) at the cursor; the cursor moves past it.
# The digits are the low bytes of one 8-byte load; a shift drops what follows them and
# brings in zero bytes as leading zeros, then three multiply-shift steps fold 8 digits
# into a number (pairs, then quads, then the two halves).  Clobbers rcx, rdx, xmm0-2.
.Lnum:
        vmovq   xmm0, qword ptr [r14]
        vpsubb  xmm1, xmm0, xmmword ptr [rip + .Lc0]
        vpminub xmm2, xmm1, xmmword ptr [rip + .Lc9]
        vpcmpeqb xmm2, xmm2, xmm1               # byte - '0' <= 9
        vpmovmskb ecx, xmm2
        not     ecx
        or      ecx, 0x100
        tzcnt   ecx, ecx                        # digits
        test    ecx, ecx
        jz      .Lerr_syntax
        mov     rax, [r14]
        add     r14, rcx
        neg     ecx
        lea     ecx, [rcx*8 + 64]               # (8 - digits) * 8
        shlx    rax, rax, rcx
        and     rax, [rip + .Lm0f]              # digit values
        imul    rax, rax, 2561                  # 10 * 256 + 1: byte k = 10 d[k] + d[k+1]
        shr     rax, 8
        and     rax, [rip + .Lqm8]
        imul    rax, rax, 6553601               # 100 * 65536 + 1
        shr     rax, 16
        and     rax, [rip + .Lqm16]
        mov     rdx, 42949672960001             # 10000 * 2^32 + 1
        imul    rax, rdx
        shr     rax, 32
        ret

# eax = the signed number at the cursor: an optional '+' or '-', then digits.
.Lsnum:
        movzx   edx, byte ptr [r14]
        cmp     dl, '-'
        je      .Lsnum_neg
        cmp     dl, '+'
        jne     .Lnum
        inc     r14
        jmp     .Lnum
.Lsnum_neg:
        inc     r14
        call    .Lnum
        neg     eax
        ret

# ---------------------------------------------------------------- union-find with offsets

# eax = representative of slot edi, (ecx, edx) = edi's offset from it.  Compresses the
# path: every node on it is re-parented to the root with its offset from the root.
# Clobbers rsi, r8-r11.
.Lfind:
        mov     eax, edi
        xor     ecx, ecx
        xor     edx, edx
.Lfind_up:
        mov     r8d, [r15 + PARENT + rax*4]
        cmp     r8d, eax
        je      .Lfind_root
        add     ecx, [r15 + OFFX + rax*4]
        add     edx, [r15 + OFFY + rax*4]
        mov     eax, r8d
        jmp     .Lfind_up
.Lfind_root:
        mov     r8d, edi                        # second walk: (r10, r11) = offset of r8 from root
        mov     r10d, ecx
        mov     r11d, edx
.Lfind_down:
        cmp     r8d, eax
        je      .Lfind_done
        mov     r9d, [r15 + PARENT + r8*4]
        mov     esi, [r15 + OFFX + r8*4]
        mov     [r15 + PARENT + r8*4], eax
        mov     [r15 + OFFX + r8*4], r10d
        sub     r10d, esi
        mov     esi, [r15 + OFFY + r8*4]
        mov     [r15 + OFFY + r8*4], r11d
        sub     r11d, esi
        mov     r8d, r9d
        jmp     .Lfind_down
.Lfind_done:
        ret

# Record pos(esi) = pos(edi) + (F_DX, F_DY): merge the two classes, or check the
# relation if they are already one.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
.Lunion:
        mov     [rbp + F_B], esi
        call    .Lfind
        mov     [rbp + F_RA], eax
        mov     [rbp + F_OAX], ecx
        mov     [rbp + F_OAY], edx
        mov     edi, [rbp + F_B]
        call    .Lfind                          # eax = rep(b), (ecx, edx) = b's offset
        mov     esi, [rbp + F_RA]
        cmp     eax, esi
        je      .Lunion_same
        mov     [r15 + PARENT + rax*4], esi     # rep(b) under rep(a): offset = oa + d - ob
        mov     r8d, [rbp + F_OAX]
        add     r8d, [rbp + F_DX]
        sub     r8d, ecx
        mov     [r15 + OFFX + rax*4], r8d
        mov     r8d, [rbp + F_OAY]
        add     r8d, [rbp + F_DY]
        sub     r8d, edx
        mov     [r15 + OFFY + rax*4], r8d
        ret
.Lunion_same:
        sub     ecx, [rbp + F_OAX]              # ob - oa must be d
        cmp     ecx, [rbp + F_DX]
        jne     .Lerr_incons
        sub     edx, [rbp + F_OAY]
        cmp     edx, [rbp + F_DY]
        jne     .Lerr_incons
        ret

# ---------------------------------------------------------------- the matrix

# Zero rcx 32-byte blocks at rdi (rcx may be 0).  Clobbers rdi, rcx, ymm0.
.Lzero:
        vpxor   ymm0, ymm0, ymm0
        test    rcx, rcx
        jz      .Lzero_done
.Lzero_loop:
        vmovdqa [rdi], ymm0
        add     rdi, 32
        dec     rcx
        jnz     .Lzero_loop
.Lzero_done:
        ret

# Bring the occupancy maps in line with row edi's value in column esi: a value whose
# magnitude is at least EPS is an entry.  The bit tests work on registers; the memory
# forms of bt/btc with a register offset are microcoded.  Clobbers rax, rcx, rdx, rsi,
# r8, xmm0.
.Lsync:
        mov     rax, rdi
        imul    rax, [rbp + F_STRIDE]
        add     rax, [rbp + F_ROWS]
        vmovsd  xmm0, qword ptr [rax + rsi*8]
        vandpd  xmm0, xmm0, xmmword ptr [rip + .Labs]
        vucomisd xmm0, qword ptr [rip + .Leps]
        setae   al                              # |value| >= EPS
        mov     r8, rdi
        shl     r8, 7
        add     r8, r15
        mov     ecx, esi
        shr     ecx, 6
        lea     r8, [r8 + ROWBITS + rcx*8]      # the row's map word for the column
        mov     rdx, [r8]
        bt      rdx, rsi
        setc    cl                              # the bit as it stands
        cmp     al, cl
        je      .Lsync_done
        btc     rdx, rsi
        mov     [r8], rdx
        shl     rsi, 7
        add     rsi, r15
        mov     ecx, edi
        shr     ecx, 6
        lea     r8, [rsi + COLBITS + rcx*8]
        mov     rdx, [r8]
        btc     rdx, rdi
        mov     [r8], rdx
.Lsync_done:
        ret

# Start row edi -= k * row esi with k = row edi[v] / row esi[v], v = edx: k goes to xmm15,
# the two row addresses to the frame, and the right-hand sides are updated here.  The
# caller then applies k to the pivot's occupied columns one at a time (.Lupdate), since
# a row never holds more than a few entries while the matrix is hundreds of columns
# wide.  Clobbers rax, rcx, rdx, xmm0-1.
.Lrowop:
        mov     rax, rdi
        imul    rax, [rbp + F_STRIDE]
        add     rax, [rbp + F_ROWS]
        mov     [rbp + F_ROWI], rax
        mov     rcx, rsi
        imul    rcx, [rbp + F_STRIDE]
        add     rcx, [rbp + F_ROWS]
        mov     [rbp + F_ROWP], rcx
        vmovsd  xmm15, qword ptr [rax + rdx*8]
        vdivsd  xmm15, xmm15, qword ptr [rcx + rdx*8]
        mov     edx, [rbp + F_C]
        vmovsd  xmm0, qword ptr [rax + rdx*8]
        vfnmadd231sd xmm0, xmm15, qword ptr [rcx + rdx*8]
        vmovsd  qword ptr [rax + rdx*8], xmm0
        vmovsd  xmm1, qword ptr [rax + rdx*8 + 8]
        vfnmadd231sd xmm1, xmm15, qword ptr [rcx + rdx*8 + 8]
        vmovsd  qword ptr [rax + rdx*8 + 8], xmm1
        ret

# Column esi of the row being reduced (row edi, F_ROWI) -= k * the pivot's entry.  A
# column the row does not hold reads as 0: the matrix is never cleared, only its
# occupancy maps are.  Ends in .Lsync.  Clobbers like .Lsync plus xmm1.
.Lupdate:
        mov     rax, [rbp + F_ROWP]
        vmovsd  xmm0, qword ptr [rax + rsi*8]
        mov     rax, [rbp + F_ROWI]
        mov     rcx, rdi
        shl     rcx, 7
        mov     edx, esi
        shr     edx, 6
        add     rcx, r15
        mov     rdx, [rcx + ROWBITS + rdx*8]
        vxorpd  xmm1, xmm1, xmm1
        bt      rdx, rsi
        jnc     .Lupdate_fma
        vmovsd  xmm1, qword ptr [rax + rsi*8]
.Lupdate_fma:
        vfnmadd231sd xmm1, xmm15, xmm0
        vmovsd  qword ptr [rax + rsi*8], xmm1
        jmp     .Lsync

# One term of a row while it is built: slot at BET[row] + \off with coefficient \k
# (a double at \kd).  Row r14.  rhs -= k * offset; a grounded class contributes
# k * (its representative's position) to the right-hand side instead of a column.
        .macro  FILLTERM off, k, kd
        mov     rax, r14
        shl     rax, 4
        mov     edi, [r15 + BET + rax + \off]
        call    .Lfind
        imul    ecx, ecx, \k
        sub     [rbp + F_RHSX], ecx
        imul    edx, edx, \k
        sub     [rbp + F_RHSY], edx
        cmp     eax, [rbp + F_GR]
        jne     1f
        mov     ecx, [rbp + F_GOX]              # pos(rep) = -go, moved to the right: += k*go
        imul    ecx, ecx, \k
        add     [rbp + F_RHSX], ecx
        mov     edx, [rbp + F_GOY]
        imul    edx, edx, \k
        add     [rbp + F_RHSY], edx
        jmp     2f
1:      mov     ecx, [r15 + COLMAP + rax*4]
        dec     ecx
        mov     rdi, r14
        imul    rdi, [rbp + F_STRIDE]
        add     rdi, [rbp + F_ROWS]
        mov     rax, r14
        shl     rax, 7
        mov     edx, ecx
        shr     edx, 6
        add     rax, r15
        mov     rdx, [rax + ROWBITS + rdx*8]
        vxorpd  xmm0, xmm0, xmm0
        bt      rdx, rcx
        jnc     3f
        vmovsd  xmm0, qword ptr [rdi + rcx*8]   # the class occurs twice in this line
3:      vaddsd  xmm0, xmm0, qword ptr [rip + \kd]
        vmovsd  qword ptr [rdi + rcx*8], xmm0
        mov     edi, r14d
        mov     esi, ecx
        call    .Lsync
2:
        .endm

# Assign a column to the class of the slot at BET[row r14] + \off unless it has one or
# is grounded.  r13d counts the columns.
        .macro  COLASSIGN off
        mov     rax, r14
        shl     rax, 4
        mov     edi, [r15 + BET + rax + \off]
        call    .Lfind
        cmp     eax, [rbp + F_GR]
        je      1f
        cmp     dword ptr [r15 + COLMAP + rax*4], 0
        jne     1f
        inc     r13d
        mov     [r15 + COLMAP + rax*4], r13d
1:
        .endm

# eax = representative of the place named by the C string at rdi, (ecx, edx) = its offset.
.Llocate:
        vpxor   xmm0, xmm0, xmm0                # the name, zero padded to 16 bytes
        vmovdqu xmmword ptr [rbp + F_NAMEBUF], xmm0
        xor     ecx, ecx
.Llocate_copy:
        movzx   eax, byte ptr [rdi + rcx]
        test    al, al
        jz      .Llocate_copied
        mov     [rbp + F_NAMEBUF + rcx], al
        inc     ecx
        cmp     ecx, 8
        jb      .Llocate_copy
.Llocate_copied:
        lea     rsi, [rbp + F_NAMEBUF]
        call    .Llookup
        mov     edi, eax
        jmp     .Lfind

# Build the matrix: number the classes that occur in between-lines, clear the row and
# column maps, fill one row per between-line.  Uses r13, r14.
.Lbuild:
        lea     rdi, [r15 + COLMAP]
        mov     ecx, 0x3000 / 32
        call    .Lzero
        xor     r13d, r13d                      # columns assigned
        xor     r14d, r14d                      # row
.Lcol_row:
        cmp     r14, r12
        jae     .Lcol_done
        COLASSIGN 0
        COLASSIGN 4
        COLASSIGN 8
        inc     r14
        jmp     .Lcol_row
.Lcol_done:
        cmp     r13d, MAXCOLS - 2
        ja      .Lerr_size
        mov     [rbp + F_C], r13d
        lea     eax, [r13 + 5]                  # W = (C + 2) rounded up to 4
        and     eax, -4
        mov     [rbp + F_W], eax
        shl     eax, 3
        mov     [rbp + F_STRIDE], rax
        mov     rax, [r15 + H_ROWS]
        add     rax, r15
        mov     [rbp + F_ROWS], rax

        lea     rdi, [r15 + ROWBITS]            # clear the R row and C column maps (not the rows)
        mov     rcx, r12
        shl     rcx, 2
        call    .Lzero
        lea     rdi, [r15 + COLBITS]
        mov     ecx, r13d
        shl     ecx, 2
        call    .Lzero

        xor     r14d, r14d                      # ---- fill: 2 rep(C) - rep(A) - rep(B) = rhs
.Lfill_row:
        cmp     r14, r12
        jae     .Lfill_done
        mov     dword ptr [rbp + F_RHSX], 0
        mov     dword ptr [rbp + F_RHSY], 0
        FILLTERM 0, 2, .Ld2
        FILLTERM 4, -1, .Ldm1
        FILLTERM 8, -1, .Ldm1
        mov     rdi, r14
        imul    rdi, [rbp + F_STRIDE]
        add     rdi, [rbp + F_ROWS]
        mov     eax, [rbp + F_C]
        vcvtsi2sd xmm0, xmm0, dword ptr [rbp + F_RHSX]
        vmovsd  qword ptr [rdi + rax*8], xmm0
        vcvtsi2sd xmm0, xmm0, dword ptr [rbp + F_RHSY]
        vmovsd  qword ptr [rdi + rax*8 + 8], xmm0
        inc     r14
        jmp     .Lfill_row
.Lfill_done:
        ret

# Eliminate column r13d from every live row but the first one holding it, the pivot,
# which is returned in rbx (-1 if no live row holds the column).  Uses r9-r11, r14.
.Lreduce:
        mov     rax, r13
        shl     rax, 7
        vmovdqa ymm0, [r15 + COLBITS + rax]     # snapshot of the rows holding v
        vmovdqa ymm1, [r15 + COLBITS + rax + 32]
        vmovdqa ymm2, [r15 + COLBITS + rax + 64]
        vmovdqa ymm3, [r15 + COLBITS + rax + 96]
        vmovdqu [rbp + F_SNAP], ymm0
        vmovdqu [rbp + F_SNAP + 32], ymm1
        vmovdqu [rbp + F_SNAP + 64], ymm2
        vmovdqu [rbp + F_SNAP + 96], ymm3
        xor     r14d, r14d                      # word of the snapshot
.Lreduce_first:
        mov     rax, [rbp + F_SNAP + r14*8]
        test    rax, rax
        jnz     .Lreduce_gotp
        inc     r14d
        cmp     r14d, 16
        jb      .Lreduce_first
        mov     rbx, -1
        ret
.Lreduce_gotp:
        tzcnt   rbx, rax                        # the first row is the pivot p
        blsr    rax, rax
        mov     [rbp + F_W0], rax
        mov     rcx, r14
        shl     rcx, 6
        add     rbx, rcx
.Lreduce_word:
        mov     rax, [rbp + F_W0]
.Lreduce_bit:
        test    rax, rax
        jz      .Lreduce_nextword
        tzcnt   r11, rax                        # row i
        blsr    rax, rax
        mov     [rbp + F_W0], rax
        mov     rcx, r14
        shl     rcx, 6
        add     r11, rcx
        mov     edi, r11d
        mov     esi, ebx
        mov     edx, r13d
        call    .Lrowop
        xor     r10d, r10d                      # row i -= k * pivot, column by column
.Lreduce_q:
        mov     rax, rbx
        shl     rax, 7
        lea     rax, [r15 + ROWBITS + rax]
        mov     r9, [rax + r10*8]
.Lreduce_col:
        test    r9, r9
        jz      .Lreduce_qnext
        tzcnt   rsi, r9
        blsr    r9, r9
        mov     rcx, r10
        shl     rcx, 6
        add     rsi, rcx
        cmp     esi, r13d
        je      .Lreduce_col                    # v itself: see below
        mov     edi, r11d
        call    .Lupdate
        jmp     .Lreduce_col
.Lreduce_qnext:
        inc     r10d
        cmp     r10d, 16
        jb      .Lreduce_q
        mov     rax, [rbp + F_ROWI]             # column v cancels exactly
        mov     ecx, r13d
        mov     qword ptr [rax + rcx*8], 0
        mov     edi, r11d
        mov     esi, r13d
        call    .Lsync
        jmp     .Lreduce_word
.Lreduce_nextword:
        inc     r14d
        cmp     r14d, 16
        jae     .Lreduce_done
        mov     rax, [rbp + F_SNAP + r14*8]
        mov     [rbp + F_W0], rax
        jmp     .Lreduce_word
.Lreduce_done:
        ret

# Retire pivot row rbx: clear its bit in the map of every column it holds, then its own
# map.  Uses r9, r10.
.Lretire:
        xor     r10d, r10d
.Lretire_q:
        mov     rax, rbx
        shl     rax, 7
        lea     rax, [r15 + ROWBITS + rax]
        mov     r9, [rax + r10*8]
        mov     qword ptr [rax + r10*8], 0
.Lretire_bit:
        test    r9, r9
        jz      .Lretire_qnext
        tzcnt   rsi, r9
        blsr    r9, r9
        mov     rcx, r10
        shl     rcx, 6
        add     rsi, rcx
        shl     rsi, 7
        mov     ecx, ebx
        shr     ecx, 6
        add     rsi, r15
        lea     rsi, [rsi + COLBITS + rcx*8]
        mov     rdx, [rsi]
        btr     rdx, rbx
        mov     [rsi], rdx
        jmp     .Lretire_bit
.Lretire_qnext:
        inc     r10d
        cmp     r10d, 16
        jb      .Lretire_q
        ret

# rax = round(xmm0) * 100000 + round(xmm1); both must be within TOL of an integer.
.Lround:
        vroundsd xmm2, xmm0, xmm0, 8            # nearest integers
        vroundsd xmm3, xmm1, xmm1, 8
        vsubsd  xmm0, xmm0, xmm2
        vsubsd  xmm1, xmm1, xmm3
        vandpd  xmm0, xmm0, xmmword ptr [rip + .Labs]
        vandpd  xmm1, xmm1, xmmword ptr [rip + .Labs]
        vmaxsd  xmm0, xmm0, xmm1
        vucomisd xmm0, qword ptr [rip + .Ltol]
        jae     .Lerr_nonint
        vcvttsd2si rax, xmm2
        vcvttsd2si rdx, xmm3
        imul    rax, rax, 100000
        add     rax, rdx
        ret

        .size   day07_solve_named, .-day07_solve_named


        .globl  day07_free
        .type   day07_free, @function
# void day07_free(void *h)
day07_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + H_MAPLEN]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day07_free, .-day07_free


        .section .rodata
        .p2align 4
.LcA:   .fill   16, 1, 'A'
.Lc25:  .fill   16, 1, 25
.Lc0:   .fill   16, 1, '0'
.Lc9:   .fill   16, 1, 9
.Labs:  .quad   0x7fffffffffffffff, 0x7fffffffffffffff
.Lm0f:  .quad   0x0f0f0f0f0f0f0f0f
.Lqm8:  .quad   0x00ff00ff00ff00ff
.Lqm16: .quad   0x0000ffff0000ffff
.Leps:  .double 1e-9                            # smaller magnitudes are cancelled entries
.Ltol:  .double 1e-3                            # a coordinate must be this close to an integer
.Ld2:   .double 2.0
.Ldm1:  .double -1.0
.Lshovel: .asciz "SHOVEL"
.Lx:    .asciz "X"

        .section .note.GNU-stack,"",@progbits
