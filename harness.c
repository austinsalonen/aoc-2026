/* harness.c -- runs every day's solution library and times each part.
 *
 * Usage: ./harness [-n repeats] [-c cpu] [day ...]
 *   -n N   repeat the solve N times after the cold run and report the best (default 200)
 *   -c N   pin to CPU N (default: the CPU with the highest max frequency, i.e. a
 *          P-core on hybrid parts; -c -1 leaves the scheduler alone)
 *   day    e.g. "3" or "day03"; default: every dayNN/ with a SOLUTION manifest
 *
 * Per day it prints both answers, the cold (first-call) solve time and the
 * best repeated time.  Loading the input file and allocating memory happen in
 * dayNN_load(), which is reported separately and not counted.
 */
#define _GNU_SOURCE
#include "aoc.h"
#include <dirent.h>
#include <sched.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

struct manifest { int day; char input[256], shared[256]; int has1, has2; long long ans1, ans2; };

static int read_manifest(const char *dir, struct manifest *m) {
    char path[512];
    snprintf(path, sizeof path, "%s/SOLUTION", dir);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    memset(m, 0, sizeof *m);
    m->day = -1;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == 0) continue;
        char *eq = strchr(p, '=');
        if (!eq) continue;
        *eq = 0;
        char *key = p, *val = eq + 1;
        while (*key && (key[strlen(key) - 1] == ' ' || key[strlen(key) - 1] == '\t')) key[strlen(key) - 1] = 0;
        while (*val == ' ' || *val == '\t') val++;
        val[strcspn(val, "\r\n")] = 0;
        while (*val && (val[strlen(val) - 1] == ' ' || val[strlen(val) - 1] == '\t')) val[strlen(val) - 1] = 0;
        if (!strcmp(key, "day")) m->day = atoi(val);
        else if (!strcmp(key, "input")) snprintf(m->input, sizeof m->input, "%s", val);
        else if (!strcmp(key, "shared")) snprintf(m->shared, sizeof m->shared, "%s", val);
        else if (!strcmp(key, "answer1")) { m->has1 = 1; m->ans1 = atoll(val); }
        else if (!strcmp(key, "answer2")) { m->has2 = 1; m->ans2 = atoll(val); }
    }
    fclose(f);
    return (m->day >= 0 && m->input[0] && m->shared[0]) ? 0 : -1;
}

static const char *check(int has, long long want, long long got) {
    return !has ? "" : want == got ? "ok" : "WRONG";
}

static int run_day(const char *dir, long repeats, double tot[4]) {
    struct manifest m;
    if (read_manifest(dir, &m) < 0) { printf("%-6s  no SOLUTION manifest, skipped\n", dir); return 1; }

    char so[768], in[768], sym[64];
    snprintf(so, sizeof so, "./%s/%s", dir, m.shared);
    snprintf(in, sizeof in, "%s/%s", dir, m.input);
    void *lib = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { printf("%-6s  cannot load %s: %s\n", dir, so, dlerror()); return 1; }
#define SYM(var, type, name) \
    snprintf(sym, sizeof sym, "day%02d_" name, m.day); \
    type var = (type)dlsym(lib, sym);
    SYM(load,  aoc_load_fn,  "load")
    SYM(solve, aoc_solve_fn, "solve")
    SYM(fre,   aoc_free_fn,  "free")
#undef SYM
    if (!load || !solve || !fre) {
        printf("%-6s  %s lacks day%02d_{load,solve,free}\n", dir, so, m.day);
        dlclose(lib); return 1;
    }

    double t0 = now_us();
    void *h = load(in);
    double tload = now_us() - t0;
    if (!h) { printf("%-6s  load(%s) failed\n", dir, in); dlclose(lib); return 1; }

    int64_t a1 = 0, a2 = 0;
    t0 = now_us();
    int rc = solve(h, &a1, &a2);
    double cold = now_us() - t0, best = cold;
    if (rc != 0) { printf("%-6s  solve failed (%d)\n", dir, rc); fre(h); dlclose(lib); return 1; }
    for (long r = 0; r < repeats; r++) {
        int64_t b1, b2;
        t0 = now_us();
        solve(h, &b1, &b2);
        double dt = now_us() - t0;
        if (b1 != a1 || b2 != a2) fprintf(stderr, "%s: inconsistent answer on repeat %ld\n", dir, r);
        if (dt < best) best = dt;
    }
    printf("day %02d  part 1: %-16lld %s\n", m.day, (long long)a1, check(m.has1, m.ans1, a1));
    printf("day %02d  part 2: %-16lld %s\n", m.day, (long long)a2, check(m.has2, m.ans2, a2));
    printf("day %02d  solve (both parts): cold %8.1f us   best of %ld: %8.1f us\n", m.day, cold, repeats + 1, best);
    printf("day %02d  load (file + alloc, not counted): %.1f us\n", m.day, tload);
    tot[0] += cold; tot[1] += best; tot[2] += 1;
    if (m.has1 && m.ans1 != a1) tot[3] += 1;
    if (m.has2 && m.ans2 != a2) tot[3] += 1;
    fre(h);
    dlclose(lib);
    return 0;
}

/* CPU with the highest cpuinfo_max_freq, or -1 if sysfs is unavailable. */
static int fastest_cpu(void) {
    int best = -1; long bestf = -1;
    for (int c = 0; c < 1024; c++) {
        char p[128]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        FILE *f = fopen(p, "r");
        if (!f) break;
        long khz = 0; if (fscanf(f, "%ld", &khz) != 1) khz = 0;
        fclose(f);
        if (khz > bestf) { bestf = khz; best = c; }
    }
    return best;
}

static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

int main(int argc, char **argv) {
    long repeats = 200; int cpu = -2;
    int opt;
    while ((opt = getopt(argc, argv, "n:c:")) != -1) {
        if (opt == 'n') repeats = atol(optarg);
        else if (opt == 'c') cpu = atoi(optarg);
        else { fprintf(stderr, "usage: %s [-n repeats] [-c cpu] [day ...]\n", argv[0]); return 2; }
    }
    if (cpu == -2) cpu = fastest_cpu();
    if (cpu >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set) == 0) printf("pinned to cpu %d\n", cpu);
        else perror("sched_setaffinity");
    }
    char *dirs[64]; int nd = 0;
    if (optind < argc) {
        for (int i = optind; i < argc && nd < 64; i++) {
            static char buf[64][16];
            const char *a = argv[i];
            if (strncmp(a, "day", 3) == 0) snprintf(buf[nd], 16, "%s", a);
            else snprintf(buf[nd], 16, "day%02d", atoi(a));
            dirs[nd] = buf[nd]; nd++;
        }
    } else {
        DIR *d = opendir(".");
        struct dirent *e;
        while (d && (e = readdir(d)) && nd < 64) {
            if (strncmp(e->d_name, "day", 3) == 0 && strlen(e->d_name) == 5) {
                char p[512]; snprintf(p, sizeof p, "%s/SOLUTION", e->d_name);
                if (access(p, R_OK) == 0) dirs[nd++] = strdup(e->d_name);
            }
        }
        if (d) closedir(d);
        qsort(dirs, nd, sizeof dirs[0], cmpstr);
    }
    if (nd == 0) { printf("no dayNN/SOLUTION manifests found\n"); return 1; }

    double tot[4] = {0, 0, 0, 0};
    for (int i = 0; i < nd; i++) run_day(dirs[i], repeats, tot);
    printf("\n%d day(s): cold total %.1f us, best total %.1f us -> sub-millisecond: %s%s\n",
           (int)tot[2], tot[0], tot[1],
           tot[1] < 1000.0 ? "YES" : "no", tot[3] ? "   (WRONG ANSWERS!)" : "");
    return tot[3] ? 1 : 0;
}
