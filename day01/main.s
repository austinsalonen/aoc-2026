# Standalone entry (no libc): ./day01 [input-file]
        .intel_syntax noprefix
        .section .rodata
defname:    .asciz "day01.in"
p1:         .ascii "part 1 = "
p2:         .ascii "part 2 = "
        .bss
        .p2align 6
inbuf:      .skip 1<<20
out:        .skip 16
line:       .skip 64

        .text
        .globl _start
_start:
        mov     rdi, [rsp + 16]            # argv[1]
        cmp     qword ptr [rsp], 2
        jae     1f
        lea     rdi, [rip + defname]
1:      xor     esi, esi                   # O_RDONLY
        mov     eax, 2                     # open
        syscall
        test    rax, rax
        js      fail
        mov     edi, eax
        lea     rsi, [rip + inbuf]
        mov     edx, (1<<20) - 64
        xor     eax, eax                   # read
        syscall
        test    rax, rax
        js      fail
        mov     rsi, rax                   # len
        lea     rdi, [rip + inbuf]
        lea     rdx, [rip + out]
        call    solve

        lea     rsi, [rip + p1]
        mov     rdi, [rip + out]
        call    print
        lea     rsi, [rip + p2]
        mov     rdi, [rip + out + 8]
        call    print
        xor     edi, edi
        jmp     exit
fail:   mov     edi, 1
exit:   mov     eax, 231                   # exit_group
        syscall

# print(rdi = value, rsi = 9-byte prefix)
print:
        lea     r8, [rip + line]
        mov     rax, [rsi]
        mov     [r8], rax
        mov     al, [rsi + 8]
        mov     [r8 + 8], al
        lea     r9, [r8 + 63]
        mov     byte ptr [r9], 10
        mov     rax, rdi
        mov     ecx, 10
2:      xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     r9
        mov     [r9], dl
        test    rax, rax
        jnz     2b
        # move digits up against the prefix
        lea     rsi, [r8 + 9]
        lea     rdx, [r8 + 64]
        sub     rdx, r9                    # digits + newline length
        mov     rcx, rdx
        mov     rdi, rsi
        mov     rsi, r9
        rep movsb
        lea     rsi, [r8]
        lea     rdx, [rdx + 9]
        mov     edi, 1
        mov     eax, 1                     # write
        syscall
        ret
        .section .note.GNU-stack,"",@progbits
