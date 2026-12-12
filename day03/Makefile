# Day 3 -- AVX-512 assembly solution (Zen 4).
#   make            builds ./day03 (driver), libday03.a and libday03.so
#   make test       runs the 16 example grids
# The solution unit is day03_solve.c + day03_simd.S with the API in day03.h.
CC      = gcc
CFLAGS  = -O2 -mavx2 -mbmi -mbmi2 -Wall -Wextra -fPIC

SOLUTION_SRCS = day03_solve.c day03_simd.S
SOLUTION_OBJS = day03_solve.o day03_simd.o

all: day03 libday03.a libday03.so

day03: day03.c libday03.a
	$(CC) $(CFLAGS) -o $@ day03.c libday03.a

libday03.a: $(SOLUTION_OBJS)
	ar rcs $@ $^

libday03.so: $(SOLUTION_OBJS)
	$(CC) -shared -o $@ $^

%.o: %.c day03.h
	$(CC) $(CFLAGS) -c -o $@ $<

%.o: %.S
	$(CC) $(CFLAGS) -c -o $@ $<

test: day03
	@for i in 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16; do \
	  printf 'test%s: ' $$i; ./day03 test$$i.in 0 | head -2 | tr '\n' ' '; echo; done

clean:
	rm -f day03 libday03.a libday03.so *.o

.PHONY: all test clean
