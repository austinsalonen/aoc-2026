# Day 8 -- AVX-512 assembly solution, no libc.
#   make        builds libday08.so (for ../harness) and ./day08 (standalone driver)
#   make test   runs the example and compares the driver with day08.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday08.so day08

libday08.so: day08.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day08: day08.c day08.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day08
	./day08 test01.in | diff - <(python3 day08.py test01.in) && echo "example matches day08.py"
	./day08 | diff - <(python3 day08.py) && echo "matches day08.py"

clean:
	rm -f libday08.so day08

.PHONY: all test clean
