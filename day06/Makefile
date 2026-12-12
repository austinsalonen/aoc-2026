# Day 6 -- AVX-512 assembly solution, no libc.
#   make        builds libday06.so (for ../harness) and ./day06 (standalone driver)
#   make test   runs the example with its anchors (expects 6 and 12,22), then the input
CC    = gcc
SHELL := /bin/bash

all: libday06.so day06

libday06.so: day06.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day06: day06.c day06.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day06
	./day06 day06.test 7 11 20 10 22 12 20 | diff - <(printf 'part 1 = 6\npart 2 = 12,22\n') && echo "example ok"
	./day06

clean:
	rm -f libday06.so day06

.PHONY: all test clean
