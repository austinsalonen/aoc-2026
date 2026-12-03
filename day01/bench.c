#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

void solve(const char *buf, size_t len, uint64_t out[2]);

static double now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    const char *fn = argc > 1 ? argv[1] : "day01.in";
    FILE *f = fopen(fn, "rb"); if (!f) { perror(fn); return 1; }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = aligned_alloc(64, (len + 127) & ~63);
    if (fread(buf, 1, len, f) != (size_t)len) return 1;
    fclose(f);

    uint64_t out[2] = {0, 0};
    double t0 = now_ns(); solve(buf, len, out); double t1 = now_ns();
    printf("part 1 = %lu\npart 2 = %lu\n", out[0], out[1]);
    printf("first (cold) call: %.0f ns\n", t1 - t0);

    enum { N = 20000 };
    static double ns[N]; static double cyc[N];
    for (int i = 0; i < N; i++) {
        uint64_t o[2];
        double a = now_ns(); uint64_t c0 = __rdtsc();
        solve(buf, len, o);
        uint64_t c1 = __rdtsc(); double b = now_ns();
        ns[i] = b - a; cyc[i] = (double)(c1 - c0);
        if (o[0] != out[0] || o[1] != out[1]) { printf("MISMATCH\n"); return 1; }
    }
    qsort(ns, N, sizeof ns[0], cmpd); qsort(cyc, N, sizeof cyc[0], cmpd);
    printf("solve(): min %.0f ns, median %.0f ns, p99 %.0f ns  (%d runs)\n",
           ns[0], ns[N/2], ns[N*99/100], N);
    printf("          min %.0f, median %.0f TSC ticks\n", cyc[0], cyc[N/2]);
    return 0;
}
