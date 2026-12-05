/* day05.c -- standalone driver: ./day05 [input]  (the harness uses libday05.so instead) */
#include <stdint.h>
#include <stdio.h>

void *day05_load(const char *path);
int   day05_solve(void *h, int64_t *part1, int64_t *part2);
void  day05_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day05.in";
    void *h = day05_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    day05_solve(h, &p1, &p2);
    printf("part 1 = %lld\npart 2 = %lld\n", (long long)p1, (long long)p2);
    day05_free(h);
    return 0;
}
