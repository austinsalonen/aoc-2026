# day07.S -- AoC 2026 day 7 "Lava Flows", x86-64 AVX-512 (F/BW/VL) + BMI1/BMI2 + FMA,
# no libc.  Tuned on an AMD Ryzen 7 255 (Zen 4).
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
# 1. Parse.  Lines are independent: each line's end comes from a walk of a newline
#    mask (vpcmpeqb of a 64-byte block into k1, kmovq), and every token boundary inside
#    a line from one mask of its spaces and commas (two vpcmpeqb of the line's first
#    32 bytes into k1/k2, kord, kmovd) walked with tzcnt/blsr.  A name is a bzhi of one
#    8-byte load, interned into an open-addressing table of 2048 slots keyed by its
#    bytes; the slot index is the name's id and indexes every other table.  A number
#    is one shifted load folded by three multiply-shift steps.
# 2. "at" and "from" lines are exact offsets between two names (the origin is a 2049th
#    name).  The parse writes them out as (a, b, dx, dy) records and a separate tight
#    loop feeds them to a union-find whose members carry their offset from the class
#    representative, so every name ends up "rep + (dx, dy)" and all 442 of these
#    lines are gone.  A class containing the origin is fully known.
# 3. "between" lines become rows of a sparse matrix over the class representatives:
#    2*rep(C) - rep(A) - rep(B) = known offsets.  A row is a vector of doubles indexed
#    by column (one column per class that occurs, two more for the right-hand sides x
#    and y) plus a 1024-bit occupancy map; each column has the map of the rows holding
#    it, and every map has a 16-bit summary of which of its words were ever written.
#    Only occupied entries are ever read, so the matrix itself is never cleared.
#    Gaussian elimination walks the columns in order: the first live row holding
#    column v is the pivot, every other row holding v gets
#    row -= (row[v] / pivot[v]) * pivot  over the pivot's occupied columns (a tzcnt
#    walk of the summarised words of its map, one scalar FMA each), and the pivot is
#    retired by clearing its bit in a live-row mask.  In this input that is 408 row
#    operations touching 1161 entries in all over 478 columns: the cost is the walk
#    per column, not arithmetic.
#    Every map access in the elimination is a qword.  64-byte vector loads of the maps
#    (vptestmq into a mask of nonzero words) read fewer instructions but cost 13% more
#    cycles: a map is written by 8-byte stores shortly before it is read, and a load
#    wider than the store it depends on cannot be forwarded and waits for the store to
#    reach L1.
# 4. The target's column is the one column never eliminated, so when the walk is done
#    any surviving row holding it reads  coef * rep(T) = rhs.  The target's own offset
#    inside its class is added and the result rounded to the nearest integer (it must be
#    within 1e-3 of one).  If no row survives the input does not determine the target.
#    A target whose class contains the origin skips the matrix entirely.  With two
#    distinct target columns the second is eliminated last and its pivot row (then an
#    equation in the two targets only) kept for back-substitution.
#
# Handle layout (one anonymous mmap, page aligned, zero filled, prefaulted):
#   [0]        n        qword, bytes of text (a trailing newline is added if missing)
#   [8]        maplen   qword
#   [16]       maxrows  qword, between-lines the row area can hold (<= 1024)
#   [24]       rows     qword, offset of the row area
#   [0x40]     live     128 bytes, rows not yet retired as pivots
#   [0x1000]   keys     2048 qwords, the name in each slot (0 = empty)
#   [0x5000]   parent   2049 dwords, union-find parent slot (2048 = the origin)
#   [0x8000]   offx     2049 dwords, offset from the parent
#   [0xB000]   offy
#   [0xE000]   colmap   2049 dwords, column + 1 of a class representative, 0 = none
#   [0x11000]  colbits  1024 x 128 bytes, the rows holding each column (during the
#                       parse: the "at"/"from" records, 16 bytes each)
#   [0x31000]  rowbits  1024 x 128 bytes, the columns held by each row
#   [0x51000]  bet      1024 x 16 bytes, the (C, A, B) slot triple of each between-line
#   [0x55000]  rowsum   1024 words, the words of each row map ever written
#   [0x55800]  colsum   1024 words, the same for each column map
#   [0x56000]  text     n bytes, followed by >= 64 zero bytes
#   [rows]     maxrows rows of up to 1024 doubles
#
# Error codes from solve: 1 a line does not parse, 2 more than 2047 names, 3 two lines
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
        .set    ROWSUM,     0x55000             # 1024 words: map words of each row ever set
        .set    COLSUM,     0x55800             # 1024 words: the same for each column
        .set    TEXT,       0x56000
        .set    LIVE,       0x40                # 128 bytes: rows not yet retired as pivots
        .set    UREC,       COLBITS             # parse only: 8192 x 16 bytes of (a, b, dx, dy)
        .set    MAXUREC,    8192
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
        .set    F_DX,       52                  # build: column + 1 of the C, A, B terms
        .set    F_DY,       56
        .set    F_NNAMES,   60                  # dword: names interned
        .set    F_B,        72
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
        .set    F_W0,       136                 # qword: rows of the colbits[v] word still to visit
        .set    F_SQ,       144                 # qword: 64 * the index of that word
        .set    F_PMASK,    152                 # qword: summary of the pivot's map
        .set    F_A2,       160                 # doubles: target 2's pivot row, a2*rep1 + b2*rep2 = r2
        .set    F_B2,       168
        .set    F_R2X,      176
        .set    F_R2Y,      184
        .set    F_PRX,      192                 # doubles: position of the primary representative
        .set    F_PRY,      200
        .set    F_NAMEBUF,  208                 # 16 bytes: a target's name, zero padded
        .set    F_SNAP,     224                 # 128 bytes: live rows of the target's column
        .set    F_SMASK,    352                 # qword: words of colbits[v] still to visit
        .set    F_NLBLK,    F_SQ                # parse only: the 64-byte block of newlines walked
        .set    F_TEND,     360                 # qword: end of the text
        .set    F_UEND,     368                 # qword: end of the room for union records
        .set    F_V,        376                 # qword: the column being eliminated
        .set    F_I,        384                 # qword: the row being reduced
        .set    F_SIZE,     392                 # keeps rsp 16-aligned after six pushes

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


# rax = the \l-byte name at \p as a key (its bytes, zero padded); \l must be 1..8.
# The text has >= 64 zero bytes of slack, so the 8-byte load is safe.  Clobbers rcx.
        .macro  KEY p, l
        lea     rcx, [\l - 1]
        cmp     rcx, 7
        ja      .Lerr_syntax
        lea     rcx, [\l*8]
        bzhi    rax, qword ptr [\p], rcx
        .endm

# eax = the \l-digit unsigned number at \p (\l is 1..8).  The digits are the low bytes
# of one 8-byte load; a shift drops what follows them and brings in zero bytes as
# leading zeros, then three multiply-shift steps fold 8 digits into a number (pairs,
# then quads, then the two halves).  Clobbers rcx.
        .macro  NUM p, l
        lea     rcx, [\l - 1]
        cmp     rcx, 7
        ja      .Lerr_syntax
        lea     rcx, [\l*8]
        neg     rcx
        add     rcx, 64                         # (8 - digits) * 8
        shlx    rax, qword ptr [\p], rcx
        and     rax, [rip + .Lm0f]              # digit values
        imul    rax, rax, 2561                  # 10 * 256 + 1: byte k = 10 d[k] + d[k+1]
        shr     rax, 8
        and     rax, [rip + .Lqm8]
        imul    rax, rax, 6553601               # 100 * 65536 + 1
        shr     rax, 16
        and     rax, [rip + .Lqm16]
        imul    rax, [rip + .Lk10000]           # 10000 * 2^32 + 1
        shr     rax, 32
        .endm

# eax = the signed number of \l bytes at \p: an optional '+' or '-', then digits.
# Advances \p and shortens \l past the sign.  Clobbers rcx.
        .macro  SNUM p, l
        movzx   ecx, byte ptr [\p]
        cmp     cl, '-'
        je      1f
        cmp     cl, '+'
        jne     2f
        inc     \p
        dec     \l
2:      NUM     \p, \l
        jmp     3f
1:      inc     \p
        dec     \l
        NUM     \p, \l
        neg     eax
3:
        .endm

# eax = representative of slot edi, (ecx, edx) = its offset: .Lfind, with the call
# skipped for a root or a root's child (most lookups), where it would change nothing.
        .macro  FIND
        mov     eax, [r15 + PARENT + rdi*4]     # a root or a root's child (most terms)
        cmp     eax, edi                        # needs no call: .Lfind would not
        jne     4f                              # change anything either
        xor     ecx, ecx
        xor     edx, edx
        jmp     5f
4:      mov     r8d, [r15 + PARENT + rax*4]
        cmp     r8d, eax
        jne     6f
        mov     ecx, [r15 + OFFX + rdi*4]
        mov     edx, [r15 + OFFY + rdi*4]
        jmp     5f
6:      call    .Lfind
5:
        .endm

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
        mov     ecx, 16384 / 128
        call    .Lzero
        mov     dword ptr [r15 + PARENT + ORIGIN*4], ORIGIN
        mov     dword ptr [r15 + OFFX + ORIGIN*4], 0
        mov     dword ptr [r15 + OFFY + ORIGIN*4], 0

        # ---- parse: intern names, union "at"/"from", list "between" ----
        # Lines do not wait on each other: their ends come from a walk of a newline
        # mask (one vpcmpeqb into k1 per 64-byte block), and inside a line every token
        # boundary comes from one mask of its spaces and commas (one 32-byte load,
        # two vpcmpeqb into k1/k2, kord, kmovd) walked with tzcnt/blsr.  So no name or
        # number has to be classified before the next one can be found.  (Two 64-byte
        # compares straight from memory were 4% slower: a 64-byte load at a line start
        # nearly always splits across cache lines.)
        mov     eax, ' '
        vpbroadcastb zmm18, eax
        mov     eax, ','
        vpbroadcastb zmm19, eax
        mov     eax, 10
        vpbroadcastb zmm20, eax
        xor     r12d, r12d                      # R, between-lines so far
        lea     r13, [r15 + UREC]               # next union record
        lea     rax, [r15 + UREC + MAXUREC*16]
        mov     [rbp + F_UEND], rax
        lea     r14, [r15 + TEXT]               # start of the line
        mov     rax, [r15 + H_N]
        add     rax, r14
        mov     [rbp + F_TEND], rax
        mov     dword ptr [rbp + F_NNAMES], 0
        mov     [rbp + F_NLBLK], r14
        vpcmpeqb k1, zmm20, [r14]
        kmovq   r11, k1                         # r11 = newlines of the block not yet reached
.Lline:
        cmp     r14, [rbp + F_TEND]
        jae     .Lparsed
        test    r11, r11
        jnz     .Lnl_got
.Lnl_block:                                     # next 64-byte block of newlines (the
        mov     rcx, [rbp + F_NLBLK]            # text ends in one, so this stops)
        add     rcx, 64
        mov     [rbp + F_NLBLK], rcx
        vpcmpeqb k1, zmm20, [rcx]
        kmovq   r11, k1
        test    r11, r11
        jz      .Lnl_block
.Lnl_got:
        tzcnt   rsi, r11
        blsr    r11, r11
        add     rsi, [rbp + F_NLBLK]            # rsi = this line's '\n'
        vmovdqu8 ymm21, [r14]                   # r8 = the line's spaces and commas (the
        vpcmpeqb k1, ymm18, ymm21               # first 32 bytes hold every one that is
        vpcmpeqb k2, ymm19, ymm21               # needed: the last token ends at the '\n')
        kord    k1, k1, k2
        kmovd   r8d, k1
        tzcnt   rdx, r8                         # the name's length
        blsr    r8, r8
        blsr    r8, r8                          # drop the two spaces of " is "
        KEY     r14, rdx
        call    .Lintern
        mov     ebx, eax
        cmp     dword ptr [r14 + rdx], 0x20736920 # " is "
        jne     .Lerr_syntax
        lea     r9, [r14 + rdx + 4]
        movzx   eax, byte ptr [r9]
        cmp     al, 'a'
        je      .Lat
        cmp     al, 'b'
        je      .Lbetween
        cmp     al, '+'
        je      .Lfrom
        cmp     al, '-'
        jne     .Lerr_syntax
.Lfrom:                                         # "B is +17,-161 from A"
        tzcnt   rdi, r8                         # the comma
        blsr    r8, r8
        add     rdi, r14
        cmp     byte ptr [rdi], ','
        jne     .Lerr_syntax
        mov     rdx, rdi
        sub     rdx, r9
        SNUM    r9, rdx
        mov     [r13 + 8], eax
        tzcnt   r10, r8                         # the space before "from"
        add     r10, r14
        cmp     dword ptr [r10], 0x6f726620     # " fro"
        jne     .Lerr_syntax
        lea     r9, [rdi + 1]
        mov     rdx, r10
        sub     rdx, r9
        SNUM    r9, rdx
        mov     [r13 + 12], eax
        lea     r9, [r10 + 6]                   # A, up to the newline
        mov     rdx, rsi
        sub     rdx, r9
        KEY     r9, rdx
        call    .Lintern
        mov     [r13], eax                      # record pos(B) = pos(A) + d
        jmp     .Lurec
.Lat:                                           # "A is at 123,456"
        blsr    r8, r8                          # drop the space after "at"
        tzcnt   rdi, r8                         # the comma
        add     rdi, r14
        cmp     byte ptr [rdi], ','
        jne     .Lerr_syntax
        add     r9, 3
        mov     rdx, rdi
        sub     rdx, r9
        NUM     r9, rdx
        mov     [r13 + 8], eax
        lea     r9, [rdi + 1]
        mov     rdx, rsi
        sub     rdx, r9
        NUM     r9, rdx
        mov     [r13 + 12], eax
        mov     dword ptr [r13], ORIGIN         # record pos(A) = origin + (x, y)
.Lurec:
        mov     [r13 + 4], ebx
        add     r13, 16
        cmp     r13, [rbp + F_UEND]
        jae     .Lerr_size
        jmp     .Lnext
.Lbetween:                                      # "C is between A and B"
        blsr    r8, r8                          # drop the space after "between"
        add     r9, 8                           # A
        tzcnt   r10, r8                         # the space after it
        add     r10, r14
        cmp     dword ptr [r10], 0x646e6120     # " and"
        jne     .Lerr_syntax
        mov     rdx, r10
        sub     rdx, r9
        KEY     r9, rdx
        call    .Lintern
        mov     edi, eax                        # A
        lea     r9, [r10 + 5]                   # B, up to the newline
        mov     rdx, rsi
        sub     rdx, r9
        KEY     r9, rdx
        call    .Lintern                        # B
        cmp     r12, [r15 + H_MAXROWS]
        jae     .Lerr_size
        mov     rcx, r12
        shl     rcx, 4
        mov     [r15 + BET + rcx], ebx
        mov     [r15 + BET + rcx + 4], edi
        mov     [r15 + BET + rcx + 8], eax
        inc     r12
.Lnext:
        lea     r14, [rsi + 1]
        jmp     .Lline

.Lparsed:
        # ---- union-find over the records, pos(b) = pos(a) + (dx, dy) ----
        # A separate tight loop: interleaved with the parse, its find chains (loads of
        # parents just stored) filled the reorder buffer and stalled the parse.
        mov     [rbp + F_UEND], r13
        lea     rbx, [r15 + UREC]
.Lu_rec:
        cmp     rbx, [rbp + F_UEND]
        jae     .Lu_done
        mov     edi, [rbx]
        FIND                                    # rep(a), a's offset
        mov     r14d, eax
        mov     esi, ecx
        add     esi, [rbx + 8]                  # (esi, r13d) = oa + d
        mov     r13d, edx
        add     r13d, [rbx + 12]
        mov     edi, [rbx + 4]
        FIND                                    # rep(b), b's offset
        cmp     eax, r14d
        je      .Lu_same
        mov     [r15 + PARENT + rax*4], r14d    # rep(b) under rep(a): offset = oa + d - ob
        sub     esi, ecx
        mov     [r15 + OFFX + rax*4], esi
        sub     r13d, edx
        mov     [r15 + OFFY + rax*4], r13d
        add     rbx, 16
        jmp     .Lu_rec
.Lu_same:
        cmp     esi, ecx                        # ob must be oa + d
        jne     .Lerr_incons
        cmp     r13d, edx
        jne     .Lerr_incons
        add     rbx, 16
        jmp     .Lu_rec
.Lu_done:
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
        vpternlogd zmm0, zmm0, zmm0, 0xff       # every row is live (rows >= R never
        vmovdqa64 [r15 + LIVE], zmm0            # occur in a column map)
        vmovdqa64 [r15 + LIVE + 64], zmm0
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
        mov     rax, r13                        # the live rows holding the column
        shl     rax, 7
        vmovdqa64 zmm0, [r15 + COLBITS + rax]
        vmovdqa64 zmm1, [r15 + COLBITS + rax + 64]
        vpandq  zmm0, zmm0, [r15 + LIVE]
        vpandq  zmm1, zmm1, [r15 + LIVE + 64]
        vmovdqu64 [rbp + F_SNAP], zmm0
        vmovdqu64 [rbp + F_SNAP + 64], zmm1
        lea     rax, [rbp + F_SNAP]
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

# eax = slot of the name whose key is in rax, interning it if new.  Clobbers rcx.
.Lintern:
        mov     rcx, 0x9E3779B97F4A7C15
        imul    rcx, rax
        shr     rcx, 53                         # 11-bit hash
.Lintern_probe:
        cmp     [r15 + KEYS + rcx*8], rax
        je      .Lintern_found
        cmp     qword ptr [r15 + KEYS + rcx*8], 0
        je      .Lintern_new
        inc     ecx                             # (never more than 2047 names, so a free
        and     ecx, 2047                       # slot always ends the probe)
        jmp     .Lintern_probe
.Lintern_new:
        inc     dword ptr [rbp + F_NNAMES]
        cmp     dword ptr [rbp + F_NNAMES], 2047
        ja      .Lerr_full
        mov     [r15 + KEYS + rcx*8], rax
        mov     [r15 + PARENT + rcx*4], ecx     # its own class, offset 0
        mov     dword ptr [r15 + OFFX + rcx*4], 0
        mov     dword ptr [r15 + OFFY + rcx*4], 0
.Lintern_found:
        mov     eax, ecx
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

# ---------------------------------------------------------------- union-find with offsets

# eax = representative of slot edi, (ecx, edx) = edi's offset from it.  Compresses the
# path: every node on it is re-parented to the root with its offset from the root.
# Clobbers r8-r11 (not rsi, rdi).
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
        mov     r9d, [r15 + OFFX + r8*4]
        mov     [r15 + OFFX + r8*4], r10d
        sub     r10d, r9d
        mov     r9d, [r15 + OFFY + r8*4]
        mov     [r15 + OFFY + r8*4], r11d
        sub     r11d, r9d
        mov     r9d, [r15 + PARENT + r8*4]
        mov     [r15 + PARENT + r8*4], eax
        mov     r8d, r9d
        jmp     .Lfind_down
.Lfind_done:
        ret

# ---------------------------------------------------------------- the matrix

# Zero rcx 128-byte blocks at rdi (64-byte aligned; rcx may be 0).  Clobbers rdi, rcx, zmm0.
.Lzero:
        vpxord  zmm0, zmm0, zmm0
        test    rcx, rcx
        jz      .Lzero_done
.Lzero_loop:
        vmovdqa64 [rdi], zmm0
        vmovdqa64 [rdi + 64], zmm0
        sub     rdi, -128
        dec     rcx
        jnz     .Lzero_loop
.Lzero_done:
        ret

# Build pass 1, one term of the between-line at rbx (= &BET[row]): find the class of the
# slot at \off, fold k * (its offset) into the row's right-hand side, and leave its
# column + 1 in the frame at \dst (0 for the grounded class, whose position -go also
# moves to the right-hand side).  A class gets the next column the first time it occurs.
        .macro  COLTERM off, k, dst
        mov     edi, [rbx + \off]
        FIND
        cmp     eax, [rbp + F_GR]
        jne     1f
        sub     ecx, [rbp + F_GOX]
        sub     edx, [rbp + F_GOY]
        xor     esi, esi
        jmp     3f
1:      mov     esi, [r15 + COLMAP + rax*4]
        test    esi, esi
        jnz     3f
        inc     r13d
        mov     [r15 + COLMAP + rax*4], r13d
        mov     esi, r13d
3:      imul    ecx, ecx, \k
        sub     [rbp + F_RHSX], ecx
        imul    edx, edx, \k
        sub     [rbp + F_RHSY], edx
        mov     [rbp + \dst], esi
        .endm

# Build pass 2, one term of row r14: column + 1 in \c (a 64-bit register, 0 = none)
# gets coefficient \kd.  rdi = the row, rsi = its map, r8 = &colbits[0][r14 / 64],
# rcx = 1 << (r14 % 64).  A class that occurs twice in the line adds to its entry.
        .macro  FILLTERM c, kd
        test    \c, \c
        jz      3f
        dec     \c
        mov     r10, \c
        shr     r10, 6
        mov     r11, [rsi + r10*8]
        bts     r11, \c
        jc      1f
        mov     [rsi + r10*8], r11
        mov     r11d, 1
        shlx    r11d, r11d, r10d
        or      [r15 + ROWSUM + r14*2], r11w
        vmovsd  xmm0, qword ptr [rip + \kd]
        vmovsd  qword ptr [rdi + \c*8], xmm0
        or      [r15 + COLSUM + \c*2], r13w
        mov     r10, \c
        shl     r10, 7
        or      [r8 + r10], rcx
        jmp     3f
1:      vmovsd  xmm0, qword ptr [rdi + \c*8]
        vaddsd  xmm0, xmm0, qword ptr [rip + \kd]
        vmovsd  qword ptr [rdi + \c*8], xmm0
3:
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

# Build the matrix.  Pass 1 resolves every term of every between-line once: class,
# column (numbered in order of first occurrence) and right-hand side, packed back over
# the line's BET entry as  dword 0 = colC+1 | colA+1 << 16, dword 1 = colB+1,
# dwords 2-3 = rhs x, y.  Pass 2 clears the row and column maps and fills the rows.
# Uses rbx, r13, r14.
.Lbuild:
        lea     rdi, [r15 + COLMAP]
        mov     ecx, 0x3000 / 128
        call    .Lzero
        xor     r13d, r13d                      # columns assigned
        lea     rbx, [r15 + BET]
        mov     r14, r12
        shl     r14, 4
        add     r14, rbx                        # end of BET
.Lcol_row:
        cmp     rbx, r14
        jae     .Lcol_done
        mov     dword ptr [rbp + F_RHSX], 0
        mov     dword ptr [rbp + F_RHSY], 0
        COLTERM 0, 2, F_DX
        COLTERM 4, -1, F_DY
        COLTERM 8, -1, F_B
        mov     eax, [rbp + F_DY]
        shl     eax, 16
        or      eax, [rbp + F_DX]
        mov     [rbx], eax
        mov     eax, [rbp + F_B]
        mov     [rbx + 4], eax
        mov     eax, [rbp + F_RHSX]
        mov     [rbx + 8], eax
        mov     eax, [rbp + F_RHSY]
        mov     [rbx + 12], eax
        add     rbx, 16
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
        call    .Lzero
        lea     rdi, [r15 + COLBITS]
        mov     ecx, r13d
        call    .Lzero
        lea     rdi, [r15 + ROWSUM]             # and both summaries
        mov     ecx, 4096 / 128
        call    .Lzero

        xor     r14d, r14d                      # ---- fill: 2 rep(C) - rep(A) - rep(B) = rhs
        lea     rbx, [r15 + BET]
        mov     rdi, [rbp + F_ROWS]
        lea     rsi, [r15 + ROWBITS]
.Lfill_row:
        cmp     r14, r12
        jae     .Lfill_done
        vcvtsi2sd xmm0, xmm0, dword ptr [rbx + 8]
        vcvtsi2sd xmm1, xmm1, dword ptr [rbx + 12]
        vunpcklpd xmm0, xmm0, xmm1
        mov     eax, [rbp + F_C]
        vmovupd xmmword ptr [rdi + rax*8], xmm0 # right-hand sides at columns C, C+1
        mov     r8, r14
        shr     r8, 6
        mov     r13d, 1                         # r13w = 1 << (r14 / 64) for COLSUM
        shlx    r13d, r13d, r8d
        lea     r8, [r15 + COLBITS + r8*8]
        mov     ecx, 1
        shlx    rcx, rcx, r14
        mov     eax, [rbx]
        movzx   edx, ax                         # C
        shr     eax, 16                         # A
        mov     r9d, [rbx + 4]                  # B
        cmp     edx, eax
        jne     1f
        cmp     edx, r9d
        je      .Lfill_next                     # one class three times: 2 - 1 - 1 = 0
1:      FILLTERM rdx, .Ld2
        FILLTERM rax, .Ldm1
        FILLTERM r9, .Ldm1
.Lfill_next:
        add     rbx, 16
        add     rdi, [rbp + F_STRIDE]
        sub     rsi, -128
        inc     r14
        jmp     .Lfill_row
.Lfill_done:
        ret

# Eliminate column r13d from every live row but the first one holding it, the pivot,
# which is returned in rbx (-1 if no live row holds the column).
#
# Every map access is a qword.  COLSUM[v] / ROWSUM[r] are 16-bit summaries of which
# words of a map have ever had a bit set (a superset of the nonzero ones), so the walks
# visit one or two words instead of sixteen, and LIVE masks out retired rows.
# For each other row i holding v:  k = row_i[v] / pivot[v], both right-hand sides in
# one 128-bit FMA, then one scalar FMA per pivot entry with the occupancy fix-up done
# on the row's map word in a register.  Column v itself goes through the same code (its
# result is a rounding residue) and its bits are then cleared unconditionally.
# Uses r8-r12, r14, xmm12-15; r13 is v again on return.
.Lreduce:
        movzx   r10d, word ptr [r15 + COLSUM + r13*2] # words of colbits[v] to visit
        mov     r9, r13
        shl     r9, 7
        add     r9, r15
        mov     rbx, -1
.Lreduce_scan:                                  # the first live row holding v: the pivot
        test    r10d, r10d
        jz      .Lreduce_ret
        tzcnt   ecx, r10d
        blsr    r10d, r10d
        mov     rdx, [r9 + COLBITS + rcx*8]
        and     rdx, [r15 + LIVE + rcx*8]
        jz      .Lreduce_scan
        tzcnt   rbx, rdx
        blsr    rdx, rdx
        shl     ecx, 6
        add     rbx, rcx
        test    rdx, rdx
        jnz     .Lreduce_some
.Lreduce_rest:                                  # any other one?  (usually not: then
        test    r10d, r10d                      # there is nothing to set up or save)
        jz      .Lreduce_ret
        tzcnt   ecx, r10d
        blsr    r10d, r10d
        mov     rdx, [r9 + COLBITS + rcx*8]
        and     rdx, [r15 + LIVE + rcx*8]
        jz      .Lreduce_rest
        shl     ecx, 6
.Lreduce_some:
        mov     [rbp + F_SMASK], r10
        mov     [rbp + F_SQ], rcx
        mov     [rbp + F_V], r13
        mov     r12, rbx                        # r12 = pivot row, r14 = its map
        imul    r12, [rbp + F_STRIDE]
        add     r12, [rbp + F_ROWS]
        mov     r14, rbx
        shl     r14, 7
        lea     r14, [r15 + ROWBITS + r14]
        movzx   eax, word ptr [r15 + ROWSUM + rbx*2]
        mov     [rbp + F_PMASK], rax            # words of the pivot's map to visit
        vmovsd  xmm12, qword ptr [r12 + r13*8]  # pivot[v]
        vmovapd xmm14, xmmword ptr [rip + .Labs]
        vmovsd  xmm13, qword ptr [rip + .Leps]
        jmp     .Lreduce_bits
.Lreduce_word:                                  # the next word of colbits[v]
        mov     rax, [rbp + F_SMASK]
        test    rax, rax
        jz      .Lreduce_done
        tzcnt   ecx, eax
        blsr    eax, eax
        mov     [rbp + F_SMASK], rax
        mov     rdx, [rbp + F_V]
        shl     rdx, 7
        add     rdx, r15
        mov     rdx, [rdx + COLBITS + rcx*8]
        and     rdx, [r15 + LIVE + rcx*8]
        shl     ecx, 6
        mov     [rbp + F_SQ], rcx
.Lreduce_bits:
        test    rdx, rdx
        jz      .Lreduce_word
        tzcnt   r11, rdx                        # row i
        blsr    rdx, rdx
        mov     [rbp + F_W0], rdx
        add     r11, [rbp + F_SQ]
        mov     [rbp + F_I], r11
        mov     rax, r11                        # row i's numbers
        imul    rax, [rbp + F_STRIDE]
        add     rax, [rbp + F_ROWS]
        mov     rsi, [rbp + F_V]
        vmovsd  xmm15, qword ptr [rax + rsi*8]  # k
        vdivsd  xmm15, xmm15, xmm12
        mov     r8, r11                         # r8 = &colbits[0][i / 64], rcx = 1 << (i % 64),
        shr     r8, 6                           # r13w = 1 << (i / 64) for COLSUM
        mov     r13d, 1
        shlx    r13d, r13d, r8d
        lea     r8, [r15 + COLBITS + r8*8]
        mov     ecx, 1
        shlx    rcx, rcx, r11
        mov     rdx, r11                        # rdx = row i's map
        shl     rdx, 7
        lea     rdx, [r15 + ROWBITS + rdx]
        mov     r11, rax                        # r11 = row i
        mov     eax, [rbp + F_C]                # both right-hand sides at once
        vmovddup xmm1, xmm15
        vmovupd xmm0, xmmword ptr [r11 + rax*8]
        vfnmadd231pd xmm0, xmm1, xmmword ptr [r12 + rax*8]
        vmovupd xmmword ptr [r11 + rax*8], xmm0
        mov     r10, [rbp + F_PMASK]
.Lrw_word:
        tzcnt   rdi, r10                        # word q of the pivot's map
        blsr    r10, r10
        mov     r9, [r14 + rdi*8]               # its columns
        mov     rax, [rdx + rdi*8]              # row i's map word q, kept in rax
        shl     edi, 6
        test    r9, r9
        jz      .Lrw_wordend
.Lrw_col:
        tzcnt   rsi, r9
        blsr    r9, r9
        or      rsi, rdi                        # column
        vmovsd  xmm0, qword ptr [r12 + rsi*8]
        bt      rax, rsi
        jnc     .Lrw_absent
        vmovsd  xmm1, qword ptr [r11 + rsi*8]   # an entry of row i: update it
        vfnmadd231sd xmm1, xmm15, xmm0
        vmovsd  qword ptr [r11 + rsi*8], xmm1
        vandpd  xmm1, xmm1, xmm14
        vucomisd xmm1, xmm13
        jb      .Lrw_flip                       # cancelled
.Lrw_next:
        test    r9, r9
        jnz     .Lrw_col
.Lrw_wordend:
        shr     edi, 3
        mov     [rdx + rdi], rax
        test    r10, r10
        jnz     .Lrw_word
        mov     rsi, [rbp + F_V]                # column v is gone from row i
        mov     eax, esi
        shr     eax, 6
        mov     r9, [rdx + rax*8]
        btr     r9, rsi
        mov     [rdx + rax*8], r9
        shl     rsi, 7
        andn    r9, rcx, [r8 + rsi]
        mov     [r8 + rsi], r9
        mov     rax, [rbp + F_PMASK]            # row i's map now spans the pivot's words
        mov     rsi, [rbp + F_I]
        or      [r15 + ROWSUM + rsi*2], ax
        mov     rdx, [rbp + F_W0]
        jmp     .Lreduce_bits
.Lrw_absent:                                    # not in row i: fill-in, -k * pivot
        vxorpd  xmm1, xmm1, xmm1
        vfnmadd231sd xmm1, xmm15, xmm0
        vmovsd  qword ptr [r11 + rsi*8], xmm1
        vandpd  xmm1, xmm1, xmm14
        vucomisd xmm1, xmm13
        jb      .Lrw_next
.Lrw_flip:                                      # the entry appeared or vanished
        btc     rax, rsi
        shl     rsi, 7
        xor     [r8 + rsi], rcx
        shr     rsi, 6
        or      [r15 + COLSUM + rsi], r13w
        jmp     .Lrw_next
.Lreduce_done:
        mov     r13, [rbp + F_V]
.Lreduce_ret:
        ret

# Retire pivot row rbx: clear its bit in LIVE.  Dead rows stay in the column maps;
# every read of a column map is ANDed with LIVE.  Uses rax, rcx.
.Lretire:
        mov     eax, ebx
        shr     eax, 6
        mov     rcx, [r15 + LIVE + rax*8]
        btr     rcx, rbx
        mov     [r15 + LIVE + rax*8], rcx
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
.Lk10000: .quad 42949672960001                 # 10000 * 2^32 + 1
.Leps:  .double 1e-9                            # smaller magnitudes are cancelled entries
.Ltol:  .double 1e-3                            # a coordinate must be this close to an integer
.Ld2:   .double 2.0
.Ldm1:  .double -1.0
.Lshovel: .asciz "SHOVEL"
.Lx:    .asciz "X"

        .section .note.GNU-stack,"",@progbits
