# Day 5 -- AVX-512 (Zen 4) assembly solution, no libc.
#   make        builds libday05.so (for ../harness) and ./day05 (standalone driver)
#   make test   runs the example and compares the driver with day05.py on both inputs
CC    = gcc
SHELL := /bin/bash

all: libday05.so day05

libday05.so: day05.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

day05: day05.c day05.S
	$(CC) -O2 -Wall -Wextra -o $@ $^

test: day05
	./day05 test01.in | diff - <(python3 day05.py test01.in) && echo "example matches day05.py"
	./day05 | diff - <(python3 day05.py) && echo "matches day05.py"

clean:
	rm -f libday05.so day05

.PHONY: all test clean
