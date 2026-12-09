/* day06.c -- standalone driver: ./day06 [input [query x1 y1 x2 y2 x3 y3]]
 * (the harness uses libday06.so instead).  Without the seven numbers the puzzle's
 * own query and anchor coordinates are used. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void *day06_load(const char *path);
int   day06_solve(void *h, int64_t *part1, int64_t *part2);
int   day06_solve_with(void *h, int64_t *part1, int64_t *part2, const int32_t params[7]);
void  day06_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day06.in";
    void *h = day06_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    int rc;
    if (argc >= 9) {
        int32_t params[7];
        for (int i = 0; i < 7; i++) params[i] = atoi(argv[2 + i]);
        rc = day06_solve_with(h, &p1, &p2, params);
    } else {
        rc = day06_solve(h, &p1, &p2);
    }
    if (rc) { fprintf(stderr, "%s: solve failed (%d)\n", path, rc); day06_free(h); return 1; }
    printf("part 1 = %lld\npart 2 = %lld,%lld\n", (long long)p1, (long long)(p2 / 100), (long long)(p2 % 100));
    day06_free(h);
    return 0;
}
