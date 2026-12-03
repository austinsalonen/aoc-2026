# lib.s -- aoc.h contract for day 1: day01_load / day01_solve / day01_free.
# No libc.  Wraps solve() from day01.s (rdi = buf, rsi = len, rdx = uint64 out[2]).
#
# Handle layout (one anonymous mmap, page aligned):
#   [0]  len          qword, bytes of input
#   [8]  maplen       qword
#   [16] out          2 qwords, solve() scratch
#   [64] data         len bytes, followed by >= 64 writable bytes (solve pads there)

        .intel_syntax noprefix
        .text

        .globl  day01_load
        .type   day01_load, @function
# void *day01_load(const char *path)
day01_load:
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
        .size   day01_load, .-day01_load


        .globl  day01_solve
        .type   day01_solve, @function
# int day01_solve(void *h, int64_t *part1, int64_t *part2)
day01_solve:
        push    rbx
        push    rbp
        push    r12
        mov     rbx, rsi
        mov     rbp, rdx
        lea     r12, [rdi + 16]                 # out[2], survives solve()
        mov     rsi, [rdi]                      # len
        add     rdi, 64                         # data
        mov     rdx, r12
        call    solve
        mov     rax, [r12]
        mov     [rbx], rax
        mov     rax, [r12 + 8]
        mov     [rbp], rax
        xor     eax, eax
        pop     r12
        pop     rbp
        pop     rbx
        ret
        .size   day01_solve, .-day01_solve


        .globl  day01_free
        .type   day01_free, @function
# void day01_free(void *h)
day01_free:
        test    rdi, rdi
        jz      .Lfree_done
        mov     rsi, [rdi + 8]
        mov     eax, 11                         # munmap(h, maplen)
        syscall
.Lfree_done:
        ret
        .size   day01_free, .-day01_free

        .section .note.GNU-stack,"",@progbits
