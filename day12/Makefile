# Day 12 -- AVX-512 (Zen 4) assembly solution, no libc.
#   make        builds libday12.so (for ../harness) and ./day12 (standalone driver)
#   make test   runs the example and compares the driver with day12.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday12.so day12

libday12.so: day12.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day12: day12.c day12.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day12
	./day12 day12.test | diff - <(python3 day12.py day12.test) && echo "example matches day12.py"
	./day12 | diff - <(python3 day12.py) && echo "matches day12.py"

clean:
	rm -f libday12.so day12

.PHONY: all test clean
