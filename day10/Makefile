# Day 10 -- x86-64 assembly solution, no libc.
#   make        builds libday10.so (for ../harness) and ./day10 (standalone driver)
#   make test   runs the example and compares the driver with day10.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday10.so day10

libday10.so: day10.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day10: day10.c day10.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day10
	./day10 day10.test | diff - <(printf 'part 1 = 48384\npart 2 = 11424\n') && echo "example ok"
	./day10 | diff - <(python3 day10.py | grep '^part') && echo "matches day10.py"

clean:
	rm -f libday10.so day10

.PHONY: all test clean
