// Batched prescribed wake. Same finite-core line integral as the native kernel.
// Sources packed as start, end, strength / (4 pi), length^2 * core^2.
#include <cmath>
#include <vector>
extern "C" void velocity(int n, int m, const double *p, const double *v,
                         double *out, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int i = 0; i < n; ++i) {
    const double x=p[3*i], y=p[3*i+1], z=p[3*i+2];
    double a=0., b=0., c=0.;
#pragma omp simd reduction(+:a,b,c)
    for (int j=0; j<m; ++j) {
      const double *s=v+j;
      const double u=s[0]-x, w=s[m]-y, t=s[2*m]-z;
      const double r=s[3*m]-x, h=s[4*m]-y, q=s[5*m]-z;
      const double dx=s[3*m]-s[0], dy=s[4*m]-s[m], dz=s[5*m]-s[2*m];
      double X=w*dz-t*dy, Y=t*dx-u*dz, Z=u*dy-w*dx;
      double d=X*X+Y*Y+Z*Z;
      double l=std::sqrt(u*u+w*w+t*t), k=std::sqrt(r*r+h*h+q*q);
      double dot=u*r+w*h+t*q, prod=l*k;
      double top=(dot>=0 ? d/(prod+dot) : prod-dot);
      // Zero denominator deliberately propagates to the finite-output gate.
      double f=s[6*m]*(l+k)*top/(prod*(d+s[7*m]));
      a+=X*f; b+=Y*f; c+=Z*f;
    }
    out[3*i]=a; out[3*i+1]=b; out[3*i+2]=c;
  }
}
