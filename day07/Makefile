# Day 7 -- AVX-512 assembly solution, no libc.
#   make        builds libday07.so (for ../harness) and ./day07 (standalone driver)
#   make test   runs the example (SHOVEL twice, expects 10185,13797), then the input
CC    = gcc
SHELL := /bin/bash

all: libday07.so day07

libday07.so: day07.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day07: day07.c day07.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day07
	./day07 day07.test SHOVEL SHOVEL | diff - <(printf 'part 1 = 10185,13797\npart 2 = 10185,13797\n') && echo "example ok"
	./day07

clean:
	rm -f libday07.so day07

.PHONY: all test clean
