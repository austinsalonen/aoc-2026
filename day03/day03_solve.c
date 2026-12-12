/* day03_solve.c -- input loading and glue around the kernels in day03_simd.S.
 * No main() here; see day03.c for the standalone driver/benchmark. */
#define _GNU_SOURCE
#include "day03.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Shared with day03_simd.S: field offsets are fixed, do not reorder. */
struct grid {
    const uint8_t *buf;
    int64_t W, H;
    uint8_t *rows, *bt, *dt;
    const uint8_t *hm;
    int32_t *xs;
    int64_t n;
    int64_t part1, part2;
    int32_t *rs;
};

extern void day03_parse_grid(struct grid *g);
extern void day03_count_squares(struct grid *g);

#define MAXDIM  160
#define TBLROWS 336                 /* must match day03_simd.S */
#define TBLSZ   (TBLROWS * 64)
#define BTHEAD  (MAXDIM * 64)        /* RTq rows H-1-x+y reach down to H-W */
#define HMROWS  (2 * MAXDIM + 16)
#define RVSZ    ((MAXDIM + 8) * 32)  /* rows[] variant, must match day03_simd.S */

struct day03 {
    struct grid g;
    uint8_t *buf;
    void *rows, *bt, *dt, *hm, *xs, *rs;
};

static void *zalloc(size_t align, size_t size) {
    size = (size + align - 1) & ~(align - 1);
    void *p = aligned_alloc(align, size);
    if (p) memset(p, 0, size);          /* also pre-faults the pages */
    return p;
}

static uint8_t *read_file(const char *path, size_t *len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) < 0) { close(fd); return NULL; }
    size_t n = (size_t)st.st_size;
    uint8_t *buf = aligned_alloc(64, (n + 256 + 63) & ~(size_t)63);
    if (!buf) { close(fd); return NULL; }
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, buf + off, n - off);
        if (r <= 0) { close(fd); free(buf); return NULL; }
        off += (size_t)r;
    }
    close(fd);
    memset(buf + n, 0, 256);            /* kernels read up to 64 bytes past the data */
    *len = n;
    return buf;
}

day03_t *day03_load(const char *path) {
    size_t len;
    uint8_t *buf = read_file(path, &len);
    if (!buf) return NULL;
    if (len == 0) { free(buf); errno = EINVAL; return NULL; }

    const uint8_t *nl = memchr(buf, '\n', len);
    int64_t W = nl ? (int64_t)(nl - buf) : (int64_t)len;
    int64_t H = (int64_t)(len + (buf[len - 1] != '\n')) / (W + 1);
    if (W < 1 || H < 1 || W > MAXDIM || H > MAXDIM) {
        fprintf(stderr, "day03: grid %ldx%ld unsupported (max %dx%d)\n",
                (long)W, (long)H, MAXDIM, MAXDIM);
        free(buf); errno = EINVAL; return NULL;
    }

    day03_t *d = calloc(1, sizeof *d);
    if (!d) { free(buf); return NULL; }
    d->buf  = buf;
    d->rows = zalloc(64, 8 * RVSZ);
    d->bt   = zalloc(64, BTHEAD + TBLSZ + 64);
    d->dt   = zalloc(64, 8 * TBLSZ + 64);
    d->xs   = zalloc(64, (size_t)(W * H) * sizeof(int32_t));
    d->hm   = zalloc(64, HMROWS * 32);
    d->rs   = zalloc(64, (size_t)(H + 1) * sizeof(int32_t));
    if (!d->rows || !d->bt || !d->dt || !d->xs || !d->hm || !d->rs) {
        day03_free(d); errno = ENOMEM; return NULL;
    }
    /* hm[k]: 256-bit mask with bits >= k set (input independent; all zero
     * for k >= 256, entries up to W+H+8 are read). */
    uint64_t *hm = d->hm;
    for (int k = 0; k < HMROWS; k++)
        for (int w = 0; w < 4; w++) {
            int lo = w * 64;
            hm[k * 4 + w] = k >= lo + 64 ? 0 : k <= lo ? ~0ULL : ~0ULL << (k - lo);
        }

    d->g.buf = buf; d->g.W = W; d->g.H = H;
    d->g.rows = d->rows; d->g.bt = (uint8_t *)d->bt + BTHEAD; d->g.dt = d->dt; d->g.hm = d->hm;
    d->g.xs = d->xs; d->g.rs = d->rs;
    return d;
}

int day03_solve(day03_t *d, int64_t *part1, int64_t *part2) {
    if (!d) return -1;
    day03_parse_grid(&d->g);
    day03_count_squares(&d->g);
    if (part1) *part1 = d->g.part1;
    if (part2) *part2 = d->g.part2;
    return 0;
}

void day03_free(day03_t *d) {
    if (!d) return;
    free(d->buf); free(d->rows); free(d->bt); free(d->dt);
    free(d->xs); free(d->hm); free(d->rs); free(d);
}

int day03_run(const char *path, int64_t *part1, int64_t *part2) {
    day03_t *d = day03_load(path);
    if (!d) return -1;
    int rc = day03_solve(d, part1, part2);
    day03_free(d);
    return rc;
}
