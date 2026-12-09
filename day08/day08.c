/* day08.c -- standalone driver: ./day08 [input]  (the harness uses libday08.so instead) */
#include <stdint.h>
#include <stdio.h>

void *day08_load(const char *path);
int   day08_solve(void *h, int64_t *part1, int64_t *part2);
const char *day08_text(void *h, int part);
void  day08_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day08.in";
    void *h = day08_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    int rc = day08_solve(h, &p1, &p2);
    if (rc) { fprintf(stderr, "%s: solve failed (%d)\n", path, rc); day08_free(h); return 1; }
    printf("part 1 = %s (%lld)\npart 2 = %s (%lld)\n",
           day08_text(h, 1), (long long)p1, day08_text(h, 2), (long long)p2);
    day08_free(h);
    return 0;
}
