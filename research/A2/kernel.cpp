// Exact first and second variations in spatial incremental rotation
// coordinates.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using namespace Eigen;
using V = Vector3d;
using M = Matrix3d;
using D = Matrix<double, Dynamic, Dynamic, RowMajor>;
using I = Matrix<int, Dynamic, Dynamic, RowMajor>;
using R = Ref<const D>;
using J = Ref<const I>;
using K12 = Matrix<double, 12, 12>;
using G12 = Matrix<double, 12, 1>;
M id = M::Identity();
M spin(V x) {
  M a;
  a << 0, -x.z(), x.y(), x.z(), 0, -x.x(), -x.y(), x.x(), 0;
  return a;
}
M second(V a, V p) {
  return .5 * (a * p.transpose() + p * a.transpose()) - a.dot(p) * id;
}
M rot(R r, int i) { return r.middleRows<3>(3 * i); }
V pos(R x, int i) { return x.row(i).transpose(); }

// axial stretch, end tangent mismatch and relative twist
py::tuple beam(R x, R r, R x0, R r0, J e, R props, double visc) {
  int n = e.rows();
  D H(n, 144), G(n, 12), out(n, 9);
#pragma omp parallel for
  for (int m = 0; m < n; ++m) {
    int i = e(m, 0), j = e(m, 1);
    V d = pos(x, j) - pos(x, i), d0 = pos(x0, j) - pos(x0, i);
    double l = d.norm(), lo = d0.norm(), L = props(m, 0), ea = props(m, 1),
           ei = props(m, 2), gj = props(m, 3);
    V t = d / l, t0 = d0 / lo, u = props.row(m).tail<3>().transpose();
    M A = rot(r, i), B = rot(r, j), Ao = rot(r0, i), Bo = rot(r0, j);
    V a = A * u, b = B * u;
    double cb = 2 * ei / L, ct = gj / (2 * L), strain = (l - L) / L;
    double U =
        .5 * ea * L * strain * strain +
        cb *
            (.5 * (a - b).squaredNorm() + 1.5 * (a + b - 2 * t).squaredNorm()) *
            .5 +
        ct * (1 - (A.transpose() * B).trace() + 2 * a.dot(b));
    // d, theta_i, theta_j are the three independent local increments
    Matrix<double, 9, 9> h = Matrix<double, 9, 9>::Zero();
    Matrix<double, 9, 1> g = Matrix<double, 9, 1>::Zero();
    M P = (id - t * t.transpose()) / l;
    auto pair = [&](const V &v, const V &w, double k) {
      g.segment<3>(3) += k * v.cross(w);
      g.segment<3>(6) += k * w.cross(v);
      h.block<3, 3>(3, 3) += k * second(v, w);
      h.block<3, 3>(6, 6) += k * second(v, w);
      h.block<3, 3>(3, 6) -= k * spin(v) * spin(w);
    };
    auto tangent = [&](const V &v, int z, double k) {
      g.head<3>() += k * P * v;
      g.segment<3>(z) += k * v.cross(t);
      h.topLeftCorner<3, 3>() -=
          k / l *
          (v.dot(t) * P + t * (P * v).transpose() + (P * v) * t.transpose());
      h.block<3, 3>(z, z) += k * second(v, t);
      h.block<3, 3>(0, z) -= k * P * spin(v);
    };
    pair(a, b, cb + 2 * ct);
    tangent(a, 3, -3 * cb);
    tangent(b, 6, -3 * cb);
    V ao = A * (Ao.transpose() * t0), bo = B * (Bo.transpose() * t0);
    tangent(ao, 3, -3 * cb * visc);
    tangent(bo, 6, -3 * cb * visc);
    M C = A * Ao.transpose(), E = B * Bo.transpose();
    for (int z = 0; z < 3; z++) {
      pair(A.col(z), B.col(z), -ct);
      pair(C.col(z), E.col(z), -ct * visc);
    }
    double F = ea * (strain + visc * (l - lo) / L);
    g.head<3>() += F * t;
    h.topLeftCorner<3, 3>() +=
        F * P + (ea * (1 + visc) / L) * t * t.transpose();
    for (int z = 0; z < 9; z++)
      for (int y = 0; y < z; y++)
        h(z, y) = h(y, z);
    int idx[12] = {0, 1, 2, 3, 4, 5, 0, 1, 2, 6, 7, 8};
    for (int z = 0; z < 12; z++) {
      double sign = z < 3 ? -1 : 1;
      G(m, z) = sign * g(idx[z]);
      for (int y = 0; y < 12; y++)
        H(m, z * 12 + y) = sign * (y < 3 ? -1 : 1) * h(idx[z], idx[y]);
    }
    double diss =
        visc * (ea / L * (l - lo) * (l - lo) +
                3 * cb * ((ao - t).squaredNorm() + (bo - t).squaredNorm()) +
                ct * (C - E).squaredNorm());
    out.row(m) << U, diss, strain, ea * strain, g(0), g(1), g(2), a.dot(b),
        t.dot(a.cross(b));
  }
  return py::make_tuple(G, H, out);
}

// Relaxed St Venant-Kirchhoff membrane. Eigenstrain derivative by divided
// differences.
py::tuple film(R x, J tr, R shape, double modulus, double tension) {
  int n = tr.rows();
  D G(n, 9), H(n, 81), out(n, 5);
#pragma omp parallel for
  for (int m = 0; m < n; m++) {
    Matrix<double, 2, 3> B;
    B.row(0) = shape.row(m).segment<3>(1);
    B.row(1) = shape.row(m).segment<3>(4);
    Matrix3d X;
    for (int i = 0; i < 3; ++i)
      X.col(i) = pos(x, tr(m, i));
    Matrix<double, 3, 2> F = X * B.transpose();
    Matrix2d S = .5 * (F.transpose() * F - Matrix2d::Identity());
    S.diagonal().array() += tension / modulus;
    SelfAdjointEigenSolver<Matrix2d> solver;
    solver.computeDirect(S);
    Matrix2d Q = solver.eigenvectors();
    Vector2d val = solver.eigenvalues(), p = val.cwiseMax(0.);
    double A = shape(m, 0), k = A * modulus;
    Matrix2d N = Q * p.asDiagonal() * Q.transpose();
    Matrix<double, 3, 2> W = F * Q;
    Matrix<double, 2, 3> L = Q.transpose() * B;
    double mix = val(1) - val(0) > 1e-12 ? (p(1) - p(0)) / (val(1) - val(0))
                                         : double(val(1) > 0);
    Matrix<double, 9, 1> s0, s1, s2;
    for (int i = 0; i < 3; i++) {
      G.row(m).segment<3>(3 * i) = (k * F * N * B.col(i)).transpose();
      s0.segment<3>(3 * i) = L(0, i) * W.col(0);
      s1.segment<3>(3 * i) = L(1, i) * W.col(1);
      s2.segment<3>(3 * i) = L(0, i) * W.col(1) + L(1, i) * W.col(0);
    }
    Map<Matrix<double, 9, 9>> h(H.row(m).data());
    h = k *
        ((val(0) > 0) * s0 * s0.transpose() +
         (val(1) > 0) * s1 * s1.transpose() + .5 * mix * s2 * s2.transpose());
    M geo = k * B.transpose() * N * B;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        h.block<3, 3>(3 * i, 3 * j).diagonal().array() += geo(i, j);
    out.row(m) << k * .5 * p.squaredNorm(), modulus * p(0), modulus * p(1),
        val(0), val(1);
  }
  return py::make_tuple(G, H, out);
}
PYBIND11_MODULE(frame2, m) {
  m.def("beam", &beam);
  m.def("film", &film);
}
