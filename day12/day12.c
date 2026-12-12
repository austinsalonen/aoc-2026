/* day12.c -- standalone driver: ./day12 [input]  (the harness uses libday12.so instead) */
#include <stdint.h>
#include <stdio.h>

void *day12_load(const char *path);
int   day12_solve(void *h, int64_t *part1, int64_t *part2);
void  day12_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day12.in";
    void *h = day12_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    int rc = day12_solve(h, &p1, &p2);
    if (rc) { fprintf(stderr, "%s: solve failed (%d)\n", path, rc); day12_free(h); return 1; }
    printf("part 1 = %lld\npart 2 = %lld\n", (long long)p1, (long long)p2);
    day12_free(h);
    return 0;
}
