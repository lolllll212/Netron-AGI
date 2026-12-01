#include "netron_svd.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void check(const double *a,size_t m,size_t n,size_t chi) {
    double u[64],s[8],vt[64],error,total=0,residual=0;
    size_t k=m<n?m:n,i,j,h,l;k=chi<k?chi:k;
    assert(netron_svd(a,m,n,chi,u,s,vt,&error)==0);
    for(i=0;i<k;++i){
        assert(s[i]>=0);if(i)assert(s[i-1]>=s[i]);
        for(j=0;j<k;++j){double x=0,y=0;
            for(h=0;h<m;++h)x+=u[h*k+i]*u[h*k+j];
            for(h=0;h<n;++h)y+=vt[i*n+h]*vt[j*n+h];
            assert(fabs(x-(i==j))<1e-9);assert(fabs(y-(i==j))<1e-9);
        }
    }
    for(i=0;i<m;++i)for(j=0;j<n;++j){double x=0;
        for(l=0;l<k;++l)x+=u[i*k+l]*s[l]*vt[l*n+j];
        residual+=(x-a[i*n+j])*(x-a[i*n+j]);total+=a[i*n+j]*a[i*n+j];
    }
    assert(fabs(error-(total?residual/total:0))<1e-9);
    if(k==(m<n?m:n))assert(residual<1e-18*fmax(1,total));
}
int main(void){
    const double identity[]={1,0,0,1},zero[]={0,0,0,0},rank1[]={1,2,2,4};
    const double tall[]={1,2,3,4,5,6},wide[]={1,2,3,4,5,6};
    const double ill[]={1,0,0,1e-12},bad[]={NAN};double u[8],s[4],v[8],e;
    check(identity,2,2,2);check(zero,2,2,2);check(rank1,2,2,2);
    check(tall,3,2,2);check(wide,2,3,2);check(tall,3,2,1);check(wide,2,3,1);check(ill,2,2,2);check(identity,2,2,1);
    assert(netron_svd(NULL,0,3,1,NULL,NULL,NULL,&e)==0);
    assert(netron_svd(bad,1,1,1,u,s,v,&e)==1);
    { const double infinite[]={INFINITY}; assert(netron_svd(infinite,1,1,1,u,s,v,&e)==1); }
    { const double scaled[]={1e200,0,0,1e188}; double uu[4],ss[2],vv[4];
      assert(netron_svd(scaled,2,2,2,uu,ss,vv,&e)==0);
      assert(fabs(ss[0]/1e200-1)<1e-12);assert(fabs(ss[1]/1e188-1)<1e-12); }

    assert(netron_svd(identity,2,2,0,u,s,v,&e)==1);
    puts("netron_svd C tests passed");return 0;
}
