all: libday01.so day01 bench
libday01.so: lib.s day01.s
	gcc -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $^
day01: main.s day01.s
	gcc -nostdlib -static -o $@ $^
bench: bench.c day01.s
	gcc -O2 -o $@ $^
clean:
	rm -f libday01.so day01 bench
.PHONY: all clean
