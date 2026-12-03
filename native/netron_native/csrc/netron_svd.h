#ifndef NETRON_SVD_H
#define NETRON_SVD_H
#include <stddef.h>
/* Row-major thin factors: U[m*k], S[k], Vt[k*n], k=min(m,n,chi).
 * Empty matrices succeed without touching buffers (error=0). chi must be >=1.
 * Status: 0 success, 1 invalid input/overflow, 2 allocation, 3 nonconvergence.
 * Input is never modified. Outputs are unspecified on failure. */
int netron_svd(const double *a, size_t m, size_t n, size_t chi,
               double *u, double *s, double *vt, double *error);
#endif
