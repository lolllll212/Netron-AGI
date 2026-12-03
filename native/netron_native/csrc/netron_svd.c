#include "netron_svd.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static double dot(const double *b, size_t rows, size_t cols, size_t p, size_t q) {
    double sum = 0.0;
    size_t i;
    for (i = 0; i < rows; ++i) sum += b[i*cols+p]*b[i*cols+q];
    return sum;
}

int netron_svd(const double *a, size_t m, size_t n, size_t chi,
               double *u, double *s, double *vt, double *error) {
    size_t r = m < n ? m : n, rows = m > n ? m : n;
    size_t i,j,p,q,sweep,k;
    double scale=0.0,total=0.0,kept=0.0;
    double *b=NULL,*v=NULL,*sigma=NULL;
    int converged=0,wide=m<n;
    if (!error || !chi) return 1;
    *error=0.0;
    if (!m || !n) return 0;
    if (m > SIZE_MAX/n || m*n > SIZE_MAX/sizeof(double) ||
        r > SIZE_MAX/r || r*r > SIZE_MAX/sizeof(double)) return 1;
    if (!a || !u || !s || !vt) return 1;
    k=chi<r?chi:r;
    for(i=0;i<m*n;++i) {
        if(!isfinite(a[i])) return 1;
        if(fabs(a[i])>scale) scale=fabs(a[i]);
    }
    b=(double*)calloc(m*n,sizeof(double));
    v=(double*)calloc(r*r,sizeof(double));
    sigma=(double*)calloc(r,sizeof(double));
    if(!b || !v || !sigma) {free(b);free(v);free(sigma);return 2;}
    for(i=0;i<rows;++i) for(j=0;j<r;++j)
        b[i*r+j]=scale ? (wide?a[j*n+i]:a[i*n+j])/scale : 0.0;
    for(i=0;i<r;++i) v[i*r+i]=1.0;
    for(sweep=0;sweep<128;++sweep) {
        int changed=0;
        for(p=0;p<r;++p) for(q=p+1;q<r;++q) {
            double aa=dot(b,rows,r,p,p),bb=dot(b,rows,r,q,q),ab=dot(b,rows,r,p,q);
            double z,t,c,sn;
            if(aa==0.0 || bb==0.0 || fabs(ab)<=8.0*DBL_EPSILON*sqrt(aa)*sqrt(bb)) continue;
            z=(bb-aa)/(2.0*ab);
            t=copysign(1.0,z)/(fabs(z)+hypot(1.0,z));
            c=1.0/sqrt(1.0+t*t);sn=c*t;
            for(i=0;i<rows;++i) {double x=b[i*r+p],y=b[i*r+q];b[i*r+p]=c*x-sn*y;b[i*r+q]=sn*x+c*y;}
            for(i=0;i<r;++i) {double x=v[i*r+p],y=v[i*r+q];v[i*r+p]=c*x-sn*y;v[i*r+q]=sn*x+c*y;}
            changed=1;
        }
        if(!changed){converged=1;break;}
    }
    if(!converged){free(b);free(v);free(sigma);return 3;}
    for(j=0;j<r;++j) sigma[j]=sqrt(dot(b,rows,r,j,j));
    /* Deterministic descending selection; move columns together. */
    for(p=0;p<r;++p) {
        q=p;
        for(j=p+1;j<r;++j) if(sigma[j]>sigma[q]) q=j;
        if(q!=p) {
            double x=sigma[p];sigma[p]=sigma[q];sigma[q]=x;
            for(i=0;i<rows;++i){x=b[i*r+p];b[i*r+p]=b[i*r+q];b[i*r+q]=x;}
            for(i=0;i<r;++i){x=v[i*r+p];v[i*r+p]=v[i*r+q];v[i*r+q]=x;}
        }
    }
    for(j=0;j<r;++j) {
        total+=sigma[j]*sigma[j];
        if(j<k) kept+=sigma[j]*sigma[j];
        if(sigma[j]>0) for(i=0;i<rows;++i) b[i*r+j]/=sigma[j];
        else {
            /* Deterministic orthonormal completion for null singular vectors. */
            size_t axis,h;
            for(axis=0;axis<rows;++axis) {
                double norm;
                for(i=0;i<rows;++i) b[i*r+j]=(i==axis)?1.0:0.0;
                for(h=0;h<2;++h) for(p=0;p<j;++p) {
                    double projection=dot(b,rows,r,p,j);
                    for(i=0;i<rows;++i)b[i*r+j]-=projection*b[i*r+p];
                }
                norm=sqrt(dot(b,rows,r,j,j));
                if(norm>0.5){for(i=0;i<rows;++i)b[i*r+j]/=norm;break;}
            }
        }
    }
    for(j=0;j<k;++j) {
        s[j]=sigma[j]*scale;
        if(!isfinite(s[j])) {free(b);free(v);free(sigma);return 1;}
        for(i=0;i<m;++i)u[i*k+j]=wide?v[i*r+j]:b[i*r+j];
        for(i=0;i<n;++i)vt[j*n+i]=wide?b[i*r+j]:v[i*r+j];
    }
    *error=total?fmax(0.0,1.0-fmin(1.0,kept/total)):0.0;
    free(b);free(v);free(sigma);return 0;
}
