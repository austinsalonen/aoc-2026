/* day10.c -- standalone driver: ./day10 [input]  (the harness uses libday10.so instead) */
#include <stdint.h>
#include <stdio.h>

void *day10_load(const char *path);
int   day10_solve(void *h, int64_t *part1, int64_t *part2);
void  day10_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day10.in";
    void *h = day10_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    int rc = day10_solve(h, &p1, &p2);
    if (rc) { fprintf(stderr, "%s: solve failed (%d)\n", path, rc); day10_free(h); return 1; }
    printf("part 1 = %lld\npart 2 = %lld\n", (long long)p1, (long long)p2);
    day10_free(h);
    return 0;
}
