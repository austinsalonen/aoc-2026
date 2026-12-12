/* day03.h -- "Day 3: Foggy Forest" solution API (AVX-512 assembly kernels).
 *
 * Intended use by a harness that runs several days:
 *
 *     day03_t *d = day03_load("day03.in");      // file I/O + allocation, not timed
 *     int64_t p1, p2;
 *     day03_solve(d, &p1, &p2);                 // the timed part: both parts in one pass
 *     day03_free(d);
 *
 * day03_solve() may be called repeatedly on the same handle (for repeated
 * timing); every call redoes the full parse and count from the raw input.
 * Requires AVX-512 F/BW/VL/VBMI2/VPOPCNTDQ, BMI1 and BMI2 (written for Zen 4).
 * Grid limit: 160 x 160.
 */
#ifndef DAY03_H
#define DAY03_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct day03 day03_t;

/* Read the input file and allocate/pre-fault all working memory.
 * Returns NULL and sets errno (or prints to stderr for bad input) on failure. */
day03_t *day03_load(const char *path);

/* Solve both parts in one pass.  Returns 0 on success. */
int day03_solve(day03_t *d, int64_t *part1, int64_t *part2);

void day03_free(day03_t *d);

/* Convenience: load + solve + free in one call.  Returns 0 on success. */
int day03_run(const char *path, int64_t *part1, int64_t *part2);

#ifdef __cplusplus
}
#endif
#endif
