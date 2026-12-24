// Stream a source tile through a block of targets before fetching the next.
// Both wings and all four oriented segments are retained for every wake ring.
#include <algorithm>
#include <cmath>
extern "C" void velocity(int n,int m,const double *p,const double *v,double *out,int threads) {
    std::fill(out,out+3*n,0.);
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
    for (int first=0; first<n; first+=24) {
        for (int s=0; s<m; s+=1024) {
            int end=std::min(s+1024,m);
            for (int i=first; i<std::min(first+24,n); ++i) {
                double x=p[3*i], y=p[3*i+1], z=p[3*i+2];
                double a=0,b=0,c=0;
                #pragma omp simd reduction(+:a,b,c)
                for (int j=s; j<end; ++j) {
                    const double *t=v+j;
                    double u=t[0]-x,w=t[m]-y,h=t[2*m]-z;
                    double r=t[3*m]-x,q=t[4*m]-y,k=t[5*m]-z;
                    double dx=t[3*m]-t[0],dy=t[4*m]-t[m],dz=t[5*m]-t[2*m];
                    double X=w*dz-h*dy,Y=h*dx-u*dz,Z=u*dy-w*dx;
                    double d=X*X+Y*Y+Z*Z;
                    double l=std::sqrt(u*u+w*w+h*h), e=std::sqrt(r*r+q*q+k*k);
                    double dot=u*r+w*q+h*k, prod=l*e;
                    double num=dot>=0 ? d : prod-dot;
                    double den=dot>=0 ? prod+dot : 1.;
                    double f=t[6*m]*(l+e)*num/(prod*(d+t[7*m])*den);
                    a+=X*f; b+=Y*f; c+=Z*f;
                }
                out[3*i]+=a; out[3*i+1]+=b; out[3*i+2]+=c;
            }
        }
    }
}
