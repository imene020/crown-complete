/* Brute-force nearest-neighbour search for the Chamfer distance.
 *
 * torch's version builds the whole (B, N, M) distance matrix and then reduces it, so it
 * is limited by memory bandwidth, not arithmetic: for N = M = 2048 and a batch of 8 that
 * is 134 MB written and read back for 100 MFLOP of actual work.
 *
 * Here both directions are found in one pass with nothing larger than the inputs ever
 * written. The inner loop streams b, which at M = 2048 is 24 kB and stays in L1, and the
 * running minimum for the b-side is updated in the same sweep.
 *
 * The gradient needs only the indices: d/da of min_j ||a - b_j||^2 is 2 (a - b_nearest),
 * so the backward pass is a gather, which is why only indices and squared distances are
 * returned.
 *
 * Build: gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o _chamfer.so _chamfer.c
 */
#include <float.h>
#include <stddef.h>

void chamfer_nn(const float *a, const float *b,
                int B, int N, int M,
                int *idx_ab, int *idx_ba,
                float *d_ab, float *d_ba)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < B; ++t) {
        const float *pa = a + (size_t)t * N * 3;
        const float *pb = b + (size_t)t * M * 3;
        int *ia = idx_ab + (size_t)t * N;
        int *ib = idx_ba + (size_t)t * M;
        float *da = d_ab + (size_t)t * N;
        float *db = d_ba + (size_t)t * M;

        for (int j = 0; j < M; ++j) { db[j] = FLT_MAX; ib[j] = 0; }

        for (int i = 0; i < N; ++i) {
            const float ax = pa[3 * i + 0];
            const float ay = pa[3 * i + 1];
            const float az = pa[3 * i + 2];
            float best = FLT_MAX;
            int bj = 0;

            for (int j = 0; j < M; ++j) {
                const float dx = ax - pb[3 * j + 0];
                const float dy = ay - pb[3 * j + 1];
                const float dz = az - pb[3 * j + 2];
                const float d = dx * dx + dy * dy + dz * dz;
                if (d < best) { best = d; bj = j; }
                if (d < db[j]) { db[j] = d; ib[j] = i; }
            }
            da[i] = best;
            ia[i] = bj;
        }
    }
}
