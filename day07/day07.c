/* day07.c -- standalone driver: ./day07 [input [name1 name2]]
 * (the harness uses libday07.so instead).  Without the two names it locates the
 * puzzle's SHOVEL and X.  Each answer comes back as x * 100000 + y. */
#include <stdint.h>
#include <stdio.h>

void *day07_load(const char *path);
int   day07_solve(void *h, int64_t *part1, int64_t *part2);
int   day07_solve_named(void *h, int64_t *part1, int64_t *part2, const char *n1, const char *n2);
void  day07_free(void *h);

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day07.in";
    void *h = day07_load(path);
    if (!h) { fprintf(stderr, "%s: cannot load\n", path); return 1; }
    int64_t p1, p2;
    int rc = argc >= 4 ? day07_solve_named(h, &p1, &p2, argv[2], argv[3]) : day07_solve(h, &p1, &p2);
    if (rc) { fprintf(stderr, "%s: solve failed (%d)\n", path, rc); day07_free(h); return 1; }
    printf("part 1 = %lld,%lld\npart 2 = %lld,%lld\n",
           (long long)(p1 / 100000), (long long)(p1 % 100000),
           (long long)(p2 / 100000), (long long)(p2 % 100000));
    day07_free(h);
    return 0;
}
