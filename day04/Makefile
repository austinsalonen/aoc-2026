# Day 4 -- AVX-512 assembly solution (AVX2 fallback), no libc.
#   make        builds libday04.so (for ../harness) and ./day04 (standalone driver)
#   make test   runs the example and compares the driver with day04.py on the input
CC    = gcc
SHELL := /bin/bash

all: libday04.so day04

libday04.so: day04.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day04: day04.c day04.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day04
	./day04 test01.in
	./day04 | diff - <(python3 day04.py) && echo "matches day04.py"

clean:
	rm -f libday04.so day04

.PHONY: all test clean
