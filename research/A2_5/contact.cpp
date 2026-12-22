#include <Eigen/Geometry>
#include <numeric>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using V = Eigen::Vector3d;
using B = Eigen::AlignedBox3d;
template <class T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;
struct Face {
  V x[3], e[3], n;
  B b;
  void init() {
    for (int i = 0; i < 3; i++) {
      b.extend(x[i]);
      e[i] = x[(i + 1) % 3] - x[i];
    }
    n = e[0].cross(e[1]);
  }
  bool hit(const Face &f) const {
    auto sep = [&](V a) {
      double l = 1e30, h = -l, r = l, s = h;
      for (int i = 0; i < 3; i++) {
        double u = a.dot(x[i]), v = a.dot(f.x[i]);
        l = std::min(l, u);
        h = std::max(h, u);
        r = std::min(r, v);
        s = std::max(s, v);
      }
      return std::max(l - s, r - h) > 1e-11 * a.norm();
    };
    if (sep(n) || sep(f.n))
      return false;
    for (auto &u : e) {
      if (sep(n.cross(u)))
        return false;
      for (auto &v : f.e)
        if (sep(u.cross(v)))
          return false;
    }
    for (auto &v : f.e)
      if (sep(f.n.cross(v)))
        return false;
    // Parallel or skew line segments
    if (n.squaredNorm() == 0 && f.n.squaredNorm() == 0) {
      V c = e[0].cross(f.e[0]);
      if (sep(e[0]) || sep(f.e[0]) || sep(c.cross(e[0])) ||
          sep(c.cross(f.e[0])) || sep(e[0].cross((x[0] - f.x[0]).cross(e[0]))))
        return false;
    }
    return true;
  }
};
struct Node {
  B box;
  int a = -1, b = -1, k = -1;
};
struct Body {
  std::vector<Face> fs;
  std::vector<Node> tree;
  int build(int l, int r) {
    int i = tree.size();
    tree.emplace_back();
    B box;
    for (int j = l; j < r; j++)
      box.extend(fs[j].b);
    tree[i].box = box;
    if (r - l == 1)
      tree[i].k = l;
    else {
      int m = (l + r) / 2;
      Eigen::Index d;
      box.sizes().maxCoeff(&d);
      std::nth_element(
          fs.begin() + l, fs.begin() + m, fs.begin() + r,
          [d](auto &u, auto &v) { return u.b.center()[d] < v.b.center()[d]; });
      tree[i].a = build(l, m);
      tree[i].b = build(m, r);
    }
    return i;
  }
  Body(Arr<double> t) {
    auto a = t.unchecked<3>();
    if (a.shape(1) != 3 || a.shape(2) != 3)
      throw std::invalid_argument("triangles");
    for (int i = 0; i < a.shape(0); i++) {
      Face f;
      for (int j = 0; j < 3; j++)
        f.x[j] = V(&a(i, j, 0));
      f.init();
      if (f.n.norm() > 1e-16)
        fs.push_back(f);
    }
    if (fs.size())
      build(0, fs.size());
  }
  bool search(const Face &f, int i = 0) {
    auto &q = tree[i];
    if (!q.box.intersects(f.b))
      return false;
    return q.k >= 0 ? f.hit(fs[q.k]) : search(f, q.a) || search(f, q.b);
  }
  Arr<int> scan(Arr<double> p, Arr<int> indices, bool self) {
    auto x = p.unchecked<3>();
    auto t = indices.unchecked<2>();
    int N = t.shape(0);
    if (x.shape(2) != 3 || t.shape(1) != 3)
      throw std::invalid_argument("shape");
    for (int j = 0; j < N; j++)
      for (int a = 0; a < 3; a++)
        if (t(j, a) < 0 || t(j, a) >= x.shape(1))
          throw std::invalid_argument("index");
    Arr<int> y({int(x.shape(0)), N});
    auto z = y.mutable_unchecked<2>();
    std::vector<Face> f(N);
    std::vector<int> id(N);
    std::iota(id.begin(), id.end(), 0);
    for (int h = 0; h < x.shape(0); h++) {
      for (int j = 0; j < N; j++) {
        auto &q = f[j];
        q.b.setEmpty();
        for (int a = 0; a < 3; a++)
          q.x[a] = V(&x(h, t(j, a), 0));
        q.init();
        z(h, j) = !tree.empty() && search(q);
      }
      if (!self)
        continue;
      std::sort(id.begin(), id.end(), [&](int a, int b) {
        return f[a].b.min()[0] < f[b].b.min()[0];
      });
      for (int k = 0; k < N; k++)
        for (int l = k + 1; l < N; l++) {
          int i = id[k], j = id[l];
          if (f[i].b.max()[0] < f[j].b.min()[0])
            break;
          if (!f[i].b.intersects(f[j].b))
            continue;
          bool adj = false;
          for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
              adj |= t(i, a) == t(j, b);
          if (!adj && f[i].hit(f[j])) {
            z(h, i) |= 2;
            z(h, j) |= 2;
          }
        }
    }
    return y;
  }
};
// Distances to segments outside the panel's own ring, excluding duplicate
// edges.
Arr<double> nearseg(Arr<double> p, Arr<double> lines, Arr<int> ids) {
  auto x = p.unchecked<3>();
  auto l = lines.unchecked<3>();
  auto t = ids.unchecked<2>();
  int M = l.shape(1), N = x.shape(1);
  if (x.shape(2) != 3 || l.shape(2) != 6 || l.shape(0) != x.shape(0) ||
      t.shape(0) != M || t.shape(1) != 2)
    throw std::invalid_argument("shape");
  Arr<double> y({int(x.shape(0)), 3});
  auto z = y.mutable_unchecked<2>();
  for (int h = 0; h < x.shape(0); h++) {
    double best = 1e9;
    int ii = -1, jj = -1;
    for (int j = 0; j < M; j++) {
      V u(&l(h, j, 0)), v(&l(h, j, 3)), d = v - u;
      V lo = u.cwiseMin(v), hi = u.cwiseMax(v);
      for (int i = 0; i < N; i++) {
        V a(&x(h, i, 0));
        double b = a[0] - std::clamp(a[0], lo[0], hi[0]);
        if (b * b >= best || i == t(j, 0) || i == t(j, 1))
          continue;
        V r = a - u;
        double s =
            (r - d * std::clamp(r.dot(d) / std::max(1e-30, d.squaredNorm()), 0.,
                                1.))
                .squaredNorm();
        if (s < best) {
          best = s;
          ii = i;
          jj = j;
        }
      }
    }
    z(h, 0) = sqrt(best);
    z(h, 1) = ii;
    z(h, 2) = jj;
  }
  return y;
}
PYBIND11_MODULE(contact, m) {
  py::class_<Body>(m, "Body")
      .def(py::init<Arr<double>>())
      .def("scan", &Body::scan);
  m.def("nearest", &nearseg);
}
