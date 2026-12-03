CC = gcc

all: libday02.so

libday02.so: day02.S
	$(CC) -shared -nostdlib -Wl,--no-undefined -Wl,-z,noexecstack -o $@ $<

clean:
	rm -f libday02.so

.PHONY: all clean
