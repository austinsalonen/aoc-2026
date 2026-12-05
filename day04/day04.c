/* day04.c -- standalone driver: ./day04 [input]  (the harness uses libday04.so instead) */
#include <stdint.h>
#include <stdio.h>

void *day04_load(const char *path);
int   day04_solve(void *h, int64_t *part1, int64_t *part2);
void  day04_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day04.in";
    void *h = day04_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    day04_solve(h, &p1, &p2);
    printf("part 1 = %lld\npart 2 = %lld\n", (long long)p1, (long long)p2);
    day04_free(h);
    return 0;
}
