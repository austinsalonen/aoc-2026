# Sub-millisecond AoC harness.  `make` builds every dayNN/ that has a SOLUTION
# manifest, then the harness; `make run` runs it.  See aoc.h for the contract.
CC     = gcc
CFLAGS = -O2 -Wall -Wextra
DAYS  := $(patsubst %/SOLUTION,%,$(sort $(wildcard day*/SOLUTION)))

all: libs harness

libs:
	@for d in $(DAYS); do $(MAKE) -s -C $$d || exit 1; done

harness: harness.c aoc.h
	$(CC) $(CFLAGS) -o $@ harness.c -ldl

run: all
	./harness

# Same report for the Python reference solutions (dayNN/dayNN.py, load/solve).
run-py:
	./harness.py

clean:
	rm -f harness
	@for d in $(DAYS); do $(MAKE) -s -C $$d clean; done

.PHONY: all libs run run-py clean
