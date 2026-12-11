# Day 9 -- AVX2 assembly solution, no libc.
#   make        builds libday09.so (for ../harness) and ./day09 (standalone driver)
#   make test   runs the examples and compares the driver with day09.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday09.so day09

libday09.so: day09.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day09: day09.c day09.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day09
	./day09 test01.in | diff - <(python3 day09.py test01.in) && echo "small example matches day09.py"
	./day09 day09.test | diff - <(python3 day09.py day09.test) && echo "large example matches day09.py"
	./day09 | diff - <(python3 day09.py) && echo "matches day09.py"

clean:
	rm -f libday09.so day09

.PHONY: all test clean
