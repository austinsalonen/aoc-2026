/* aoc.h -- contract between the sub-millisecond harness and each day.
 *
 * Day NN lives in ./dayNN/ and provides:
 *   dayNN/SOLUTION          key = value manifest; keys used by the harness:
 *                             day      = N
 *                             input    = dayNN.in          (relative to dayNN/)
 *                             shared   = libdayNN.so       (relative to dayNN/)
 *                             answer1  = ...   answer2 = ...   (optional, checked)
 *                             python   = dayNN.py          (used by harness.py, see there)
 *   dayNN/libdayNN.so       built by `make -C dayNN`, exporting (C ABI):
 *       void *dayNN_load(const char *input_path);               file I/O + allocation; not timed
 *       int   dayNN_solve(void *h, int64_t *part1, int64_t *part2);  timed: both parts, one pass
 *       void  dayNN_free(void *h);
 *
 * Only the solution code (plus reading the input) is in the shared object;
 * loading the binary, timing and printing are the harness's job.
 */
#ifndef AOC_H
#define AOC_H
#include <stdint.h>
typedef void *(*aoc_load_fn)(const char *);
typedef int   (*aoc_solve_fn)(void *, int64_t *, int64_t *);
typedef void  (*aoc_free_fn)(void *);
#endif
