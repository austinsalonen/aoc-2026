/* day03.c -- standalone driver and benchmark for the Day 3 solution.
 * The solution itself lives in day03_solve.c + day03_simd.S (see day03.h).
 * Usage: ./day03 [input] [repeats]      (repeats defaults to 1000; 0 = none) */
#include "day03.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "day03.in";
    long repeats = argc > 2 ? atol(argv[2]) : 1000;

    day03_t *d = day03_load(path);
    if (!d) { perror(path); return 1; }

    int64_t p1, p2;
    double t0 = now_us();
    day03_solve(d, &p1, &p2);
    double first = now_us() - t0;

    printf("part 1: %ld\n", (long)p1);
    printf("part 2: %ld\n", (long)p2);
    printf("first run (parse + solve): %.1f us\n", first);

    if (repeats > 0) {
        double best = 1e30, total = 0;
        for (long r = 0; r < repeats; r++) {
            int64_t q1, q2;
            t0 = now_us();
            day03_solve(d, &q1, &q2);
            double dt = now_us() - t0;
            total += dt;
            if (dt < best) best = dt;
            if (q1 != p1 || q2 != p2) { fprintf(stderr, "mismatch!\n"); return 1; }
        }
        printf("%ld repeats: best %.1f us, mean %.1f us\n", repeats, best, total / repeats);
    }
    day03_free(d);
    return 0;
}
