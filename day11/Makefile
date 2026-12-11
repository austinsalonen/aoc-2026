# Day 11 -- AVX2 assembly solution, no libc.
#   make        builds libday11.so (for ../harness) and ./day11 (standalone driver)
#   make test   runs the example and compares the driver with day11.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday11.so day11

libday11.so: day11.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day11: day11.c day11.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day11
	./day11 day11.test | diff - <(python3 day11.py day11.test) && echo "example matches day11.py"
	./day11 | diff - <(python3 day11.py) && echo "matches day11.py"

clean:
	rm -f libday11.so day11

.PHONY: all test clean
