/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

// Builds the QFVS-2 dual mesh of the Tet10 and of its Tri6 faces in reference
// space, computes the shared-point tables, checks them, and writes
// Tet10SCSElement.h, Tet10SCVElement.h and Tri6SCSElement.h (design document,
// "Computing the QFVS-2 tables").
//
//   1. Parameters: alpha along the edges, beta along the face medians, gamma
//      from each vertex toward the centroid of the opposite face.
//   2. Points: edge points, median points, vertex points, face centroids and
//      the element centroid, from the reference vertices.
//   3. Control volumes: a vertex volume is 6 sub-tets, an edge volume 12.
//      SCV weight W(s, ip) = int_s N_ip dV.
//   4. Interfaces: 24 triangles (vertex volume | edge volume) and 12
//      quadrilaterals (edge volume | edge volume), planar in reference space.
//      A_ref(s) is the area vector from the left toward the right volume and
//      w(ip, s) = int_s N_ip dA / |A_ref(s)|.
//   5. Checks: the volumes sum to the element, each column of w sums to 1,
//      every control volume is closed, and the divergence theorem holds for a
//      quadratic field with the shared-point rule.
//   6. Tri6 face: a vertex owns a quadrilateral, an edge node a pentagon.
//      Face weight W2(ip, s) = int_s N_ip dA in the reference triangle.
//   7. Headers: each entry is the double nearest the computed value, written
//      with 17 significant digits (round trip checked).
//
// The integrands N_ip are quadratic, so the degree-2 rules on the sub-tets
// and sub-triangles integrate them exactly. All arithmetic is double-double
// (about 32 digits), so cancellation in the sums does not reach the written
// doubles.
//
// build: c++ -std=c++20 -O2 -o generate_tet10_tables generate_tet10_tables.cpp
// usage: generate_tet10_tables [output directory]
//        (default: include/element, located from this file's path)

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Double-double number: value = hi + lo, |lo| <= ulp(hi)/2
struct Real
{
  double hi = 0.0;
  double lo = 0.0;
  Real() = default;
  Real(const double h) : hi(h) {}
  Real(const double h, const double l) : hi(h), lo(l) {}
  double to_double() const { return hi + lo; }
};

Real quick_two_sum(const double a, const double b)
{
  const double s = a + b;
  return {s, b - (s - a)};
}

Real two_sum(const double a, const double b)
{
  const double s = a + b;
  const double v = s - a;
  return {s, (a - (s - v)) + (b - v)};
}

Real operator+(const Real& x, const Real& y)
{
  const Real s = two_sum(x.hi, y.hi);
  const Real t = two_sum(x.lo, y.lo);
  const Real u = quick_two_sum(s.hi, s.lo + t.hi);
  return quick_two_sum(u.hi, u.lo + t.lo);
}

Real operator-(const Real& x) { return {-x.hi, -x.lo}; }
Real operator-(const Real& x, const Real& y) { return x + (-y); }

Real operator*(const Real& x, const Real& y)
{
  const double p = x.hi * y.hi;
  const double e = std::fma(x.hi, y.hi, -p);
  return quick_two_sum(p, e + (x.hi * y.lo + x.lo * y.hi));
}

Real operator/(const Real& x, const Real& y)
{
  const double q1 = x.hi / y.hi;
  Real r = x - Real(q1) * y;
  const double q2 = r.hi / y.hi;
  r = r - Real(q2) * y;
  const double q3 = r.hi / y.hi;
  return quick_two_sum(q1, q2) + Real(q3);
}

Real& operator+=(Real& x, const Real& y) { return x = x + y; }
bool operator<(const Real& x, const Real& y) { return (x - y).hi < 0.0; }

Real sqrt(const Real& a)
{
  if (a.hi <= 0.0) return Real(0.0);
  const double q = std::sqrt(a.hi);
  const Real r = a - Real(q) * Real(q);
  return quick_two_sum(q, r.hi / (2.0 * q));
}

Real abs(const Real& a) { return a.hi < 0.0 ? -a : a; }

using Vec = std::array<Real, 3>;
using Triangle = std::array<Vec, 3>;
using Tet = std::array<Vec, 4>;

Vec operator+(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec operator-(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec operator*(const Real& c, const Vec& a) { return {c * a[0], c * a[1], c * a[2]}; }
Vec operator/(const Vec& a, const Real& c) { return {a[0] / c, a[1] / c, a[2] / c}; }
Real dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Real norm(const Vec& a) { return sqrt(dot(a, a)); }
Vec cross(const Vec& a, const Vec& b)
{
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

void require(const bool ok, const std::string& what)
{
  if (!ok) throw std::runtime_error("generate_tet10_tables: " + what);
}

// QFVS-2 parameters (Yang, Wang and Li)
struct Parameters
{
  Real alpha;
  Real beta;
  Real gamma;
};

Parameters qfvs2_parameters()
{
  const Real alpha = Real(0.5) - sqrt(Real(3.0)) / 6.0;
  const Real c = Real(1.0) - Real(2.0) * alpha / 3.0;
  const Real beta = c - sqrt(c * c - Real(2.0) / (Real(27.0) * alpha));
  // gamma: alpha beta gamma (-1 + alpha/2 + 3 beta/8 + gamma/3) + 1/480 = 0, the smaller root
  const Real a2 = alpha * beta / 3.0;
  const Real a1 = alpha * beta * (Real(-1.0) + alpha / 2.0 + Real(3.0) * beta / 8.0);
  const Real a0 = Real(1.0) / 480.0;
  const Real gamma = (-a1 - sqrt(a1 * a1 - Real(4.0) * a2 * a0)) / (Real(2.0) * a2);
  require(abs(a2 * gamma * gamma + a1 * gamma + a0).to_double() < 1e-28 && gamma.hi > 0.0 && gamma.hi < 1.0,
          "gamma");
  return {alpha, beta, gamma};
}

// Dual-mesh points of a reference simplex with vertices vertex[i]
struct DualPoints
{
  const Vec* vertex;
  Parameters p;

  // On edge i-j at fraction alpha from vertex i
  Vec edge_point(int i, int j) const { return vertex[i] + p.alpha * (vertex[j] - vertex[i]); }
  // Midpoint of edge j-k
  Vec edge_midpoint(int j, int k) const { return Real(0.5) * (vertex[j] + vertex[k]); }
  // On the median from vertex i to the midpoint of edge j-k at fraction beta
  Vec median_point(int i, int j, int k) const { return vertex[i] + p.beta * (edge_midpoint(j, k) - vertex[i]); }
  // Centroid of the face i, j, k
  Vec face_centroid(int i, int j, int k) const { return (vertex[i] + vertex[j] + vertex[k]) / 3.0; }
};

// Tet only: on the line from vertex i to the centroid of the opposite face at fraction gamma
Vec vertex_point(const DualPoints& d, int i)
{
  int o[3];
  int n = 0;
  for (int x = 0; x < 4; ++x) if (x != i) o[n++] = x;
  return d.vertex[i] + d.p.gamma * (d.face_centroid(o[0], o[1], o[2]) - d.vertex[i]);
}

// Reference Tet10: vertices, then edge nodes 4 = 0-1, 5 = 1-2, 6 = 2-0, 7 = 0-3, 8 = 1-3, 9 = 2-3
const Vec tetVertex[4] = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
const int tetEdge[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
const Vec tetCentroid = Real(0.25) * (tetVertex[0] + tetVertex[1] + tetVertex[2] + tetVertex[3]);

// Reference Tri6 (xi, eta, 0): vertices, then edge nodes 3 = 0-1, 4 = 1-2, 5 = 2-0
const Vec triVertex[3] = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
const int triEdge[3][2] = {{0, 1}, {1, 2}, {0, 2}};

template <int NumEdges>
int edge_node(const int (&edges)[NumEdges][2], int numVertices, int i, int j)
{
  for (int n = 0; n < NumEdges; ++n)
    if ((edges[n][0] == i && edges[n][1] == j) || (edges[n][0] == j && edges[n][1] == i)) return numVertices + n;
  throw std::runtime_error("generate_tet10_tables: no edge");
}

int tet_edge_node(int i, int j) { return edge_node(tetEdge, 4, i, j); }
int tri_edge_node(int i, int j) { return edge_node(triEdge, 3, i, j); }

Vec tet_node(int n)
{
  if (n < 4) return tetVertex[n];
  return Real(0.5) * (tetVertex[tetEdge[n - 4][0]] + tetVertex[tetEdge[n - 4][1]]);
}

// Quadratic shape functions
std::array<Real, 10> tet10_shape(const Vec& x)
{
  const Real l[4] = {Real(1.0) - (x[0] + x[1] + x[2]), x[0], x[1], x[2]};
  std::array<Real, 10> n;
  for (int i = 0; i < 4; ++i) n[i] = l[i] * (Real(2.0) * l[i] - 1.0);
  for (int e = 0; e < 6; ++e) n[4 + e] = Real(4.0) * l[tetEdge[e][0]] * l[tetEdge[e][1]];
  return n;
}

std::array<Real, 6> tri6_shape(const Vec& x)
{
  const Real l[3] = {Real(1.0) - (x[0] + x[1]), x[0], x[1]};
  std::array<Real, 6> n;
  for (int i = 0; i < 3; ++i) n[i] = l[i] * (Real(2.0) * l[i] - 1.0);
  for (int e = 0; e < 3; ++e) n[3 + e] = Real(4.0) * l[triEdge[e][0]] * l[triEdge[e][1]];
  return n;
}

// Degree-2 rules: 4 points on a tet, 3 points on a triangle
Real tet_volume(const Tet& t) { return abs(dot(t[1] - t[0], cross(t[2] - t[0], t[3] - t[0]))) / 6.0; }

Real triangle_area(const Triangle& t) { return Real(0.5) * norm(cross(t[1] - t[0], t[2] - t[0])); }

template <typename F>
auto tet_integral(const Tet& t, F f)
{
  const Real a = (Real(5.0) + Real(3.0) * sqrt(Real(5.0))) / 20.0;
  const Real b = (Real(5.0) - sqrt(Real(5.0))) / 20.0;
  decltype(f(t[0])) sum{};
  for (int q = 0; q < 4; ++q) {
    Vec x{};
    for (int v = 0; v < 4; ++v) x = x + (v == q ? a : b) * t[v];
    const auto fx = f(x);
    for (std::size_t n = 0; n < sum.size(); ++n) sum[n] += fx[n];
  }
  const Real vol = tet_volume(t);
  for (auto& s : sum) s = vol * s / 4.0;
  return sum;
}

template <typename F>
auto triangle_integral(const Triangle& t, F f)
{
  const Real major = Real(2.0) / 3.0;
  const Real minor = Real(1.0) / 6.0;
  decltype(f(t[0])) sum{};
  for (int q = 0; q < 3; ++q) {
    Vec x{};
    for (int v = 0; v < 3; ++v) x = x + (v == q ? major : minor) * t[v];
    const auto fx = f(x);
    for (std::size_t n = 0; n < sum.size(); ++n) sum[n] += fx[n];
  }
  const Real area = triangle_area(t);
  for (auto& s : sum) s = area * s / 3.0;
  return sum;
}

std::vector<int> others(int numVertices, int i)
{
  std::vector<int> o;
  for (int x = 0; x < numVertices; ++x) if (x != i) o.push_back(x);
  return o;
}

// Tet10 control volumes as sub-tets: cells[node]
std::vector<std::vector<Tet>> tet10_control_volumes(const DualPoints& d)
{
  std::vector<std::vector<Tet>> cells(10);
  // vertex volume i: per pair (p, q) of the other vertices, two sub-tets
  for (int i = 0; i < 4; ++i) {
    const auto o = others(4, i);
    for (int m = 0; m < 3; ++m) {
      for (int n = m + 1; n < 3; ++n) {
        for (const int e : {o[m], o[n]}) {
          cells[i].push_back({tetVertex[i], d.edge_point(i, e), d.median_point(i, o[m], o[n]), vertex_point(d, i)});
        }
      }
    }
  }
  // edge volume i-j: cones from the edge midpoint over 12 triangles
  for (int i = 0; i < 4; ++i) {
    for (int j = i + 1; j < 4; ++j) {
      std::vector<int> kl;
      for (int x = 0; x < 4; ++x) if (x != i && x != j) kl.push_back(x);
      const Vec apex = d.edge_midpoint(i, j);
      for (const auto& [s, t] : {std::pair{i, j}, std::pair{j, i}}) {
        for (const int r : kl) {
          const Vec q = vertex_point(d, s);
          cells[tet_edge_node(i, j)].push_back({apex, q, d.edge_point(s, t), d.median_point(s, t, r)});
          cells[tet_edge_node(i, j)].push_back({apex, q, d.median_point(s, t, r), d.face_centroid(i, j, r)});
          cells[tet_edge_node(i, j)].push_back({apex, q, d.face_centroid(i, j, r), tetCentroid});
        }
      }
    }
  }
  return cells;
}

// Tet10 interfaces: left node, right node, triangles
struct Interface
{
  int left;
  int right;
  std::vector<Triangle> triangles;
};

std::vector<Interface> tet10_interfaces(const DualPoints& d)
{
  std::vector<Interface> faces;
  // vertex volume s | edge volume s-t: one triangle per face s, t, r
  for (int s = 0; s < 4; ++s)
    for (int t = 0; t < 4; ++t) {
      if (t == s) continue;
      for (int r = 0; r < 4; ++r) {
        if (r == s || r == t) continue;
        faces.push_back({s, tet_edge_node(s, t), {{d.edge_point(s, t), d.median_point(s, t, r), vertex_point(d, s)}}});
      }
    }
  // edge volume s-t | edge volume s-r: quadrilateral split into two triangles
  for (int s = 0; s < 4; ++s) {
    const auto o = others(4, s);
    for (int m = 0; m < 3; ++m)
      for (int n = m + 1; n < 3; ++n) {
        const int t = o[m];
        const int r = o[n];
        const Vec q[4] = {vertex_point(d, s), d.median_point(s, t, r), d.face_centroid(s, t, r), tetCentroid};
        faces.push_back({tet_edge_node(s, t), tet_edge_node(s, r), {{q[0], q[1], q[2]}, {q[0], q[2], q[3]}}});
      }
  }
  require(faces.size() == 36, "36 interfaces");
  return faces;
}

// Pieces of each control volume on the element boundary, as (node, triangles); used by the checks
std::vector<std::pair<int, std::vector<Triangle>>> tet10_boundary_pieces(const DualPoints& d)
{
  std::vector<std::pair<int, std::vector<Triangle>>> out;
  const int sides[4][3] = {{0, 1, 3}, {1, 2, 3}, {0, 3, 2}, {0, 2, 1}};
  for (const auto& f : sides) {
    // vertex i of the side: quadrilateral (vertex, two edge points, median point)
    for (int m = 0; m < 3; ++m) {
      const int i = f[m];
      const int j = f[m == 0 ? 1 : 0];
      const int k = f[m == 2 ? 1 : 2];
      out.push_back({i, {{tetVertex[i], d.edge_point(i, j), d.median_point(i, j, k)},
                         {tetVertex[i], d.median_point(i, j, k), d.edge_point(i, k)}}});
    }
    // edge i-j of the side: pentagon (two edge points, two median points, side centroid)
    for (int m = 0; m < 3; ++m)
      for (int n = m + 1; n < 3; ++n) {
        const int i = f[m];
        const int j = f[n];
        const int k = f[3 - m - n];
        const Vec poly[5] = {d.edge_point(i, j), d.edge_point(j, i), d.median_point(j, i, k),
                             d.face_centroid(f[0], f[1], f[2]), d.median_point(i, j, k)};
        std::vector<Triangle> tris;
        for (int p = 1; p < 4; ++p) tris.push_back({poly[0], poly[p], poly[p + 1]});
        out.push_back({tet_edge_node(i, j), tris});
      }
  }
  return out;
}

// Tri6 sub-faces as triangles: sub[node]
std::vector<std::vector<Triangle>> tri6_subfaces(const DualPoints& d)
{
  std::vector<std::vector<Triangle>> sub(6);
  // vertex i: quadrilateral (vertex, two edge points, median point)
  for (int i = 0; i < 3; ++i) {
    const auto o = others(3, i);
    const int j = o[0];
    const int k = o[1];
    sub[i] = {{triVertex[i], d.edge_point(i, j), d.median_point(i, j, k)},
              {triVertex[i], d.median_point(i, j, k), d.edge_point(i, k)}};
  }
  // edge node i-j: pentagon (two edge points, two median points, centroid)
  const Vec centroid = d.face_centroid(0, 1, 2);
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j) {
      const int k = 3 - i - j;
      const Vec poly[5] = {d.edge_point(i, j), d.edge_point(j, i), d.median_point(j, i, k), centroid,
                           d.median_point(i, j, k)};
      for (int p = 1; p < 4; ++p) sub[tri_edge_node(i, j)].push_back({poly[0], poly[p], poly[p + 1]});
    }
  return sub;
}

// 17 significant digits round-trip a double; the check makes that explicit
std::string format_double(const Real& r)
{
  const double v = r.to_double();
  if (std::abs(v) <= 1e-300) return "0.0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  std::string s(buf);
  require(std::strtod(s.c_str(), nullptr) == v, "round trip of " + s);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
  return s;
}

// Shortest round-trip form, for the parameter comment
std::string shortest(const Real& r)
{
  char buf[64];
  const auto end = std::to_chars(buf, buf + sizeof(buf), r.to_double());
  return std::string(buf, end.ptr);
}

std::string sign_text(const Real& v) { return v.hi > 0.0 ? "1.0" : "-1.0"; }

std::string node_text(const Real& v) { return std::to_string(int(v.hi)); }

template <typename Row>
std::string rows_text(const std::vector<Row>& rows, std::string (*entry)(const Real&))
{
  std::string s;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    if (r > 0) s += ",\n      ";
    s += "{";
    for (std::size_t c = 0; c < rows[r].size(); ++c) {
      if (c > 0) s += ", ";
      s += entry(rows[r][c]);
    }
    s += "}";
  }
  return s;
}

void replace_once(std::string& text, const std::string& key, const std::string& value)
{
  const auto at = text.find(key);
  require(at != std::string::npos && text.find(key, at + 1) == std::string::npos, "placeholder " + key);
  text.replace(at, key.size(), value);
}

const char* scsTemplate = R"TEMPLATE(/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TET10_SCS_ELEMENT_H
#define TET10_SCS_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Tet10 sub-control-surface (SCS) element on the quadratic dual mesh QFVS-2
// (Yang, Wang and Li):
@QFVS@
// The 36 interior SCS faces (24 triangles between a vertex control volume and
// an edge control volume, 12 quads between two edge control volumes) are
// integrated with shared points, the 10 nodes: the flux at each node is
// interpolated with the shape functions and integrated exactly over every
// face, so each ip serves all 36 interfaces.

namespace mare{
namespace cvfem{

struct Tet10SCSElement
{
  static constexpr int nodesPerElement = 10;
  static constexpr int numScsIp        = 10;
  static constexpr int numIpInterfaces = 36;
  static constexpr int spatialDim      = 3;
  static constexpr int numFaces        = 4;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Element coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape-function derivatives: [SCS integration point][node][dimension]
  using DndxView =
    Kokkos::View<
      double***,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // SCS area vectors: [SCS integration point][interface][dimension]
  using AreaVecView =
    Kokkos::View<
      double***,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape functions at the SCS integration points: [SCS integration point][node]
  using ShapeFcnView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Scratch requirements are exposed independently.
  // An algorithm only allocates what it actually uses.
  static constexpr std::size_t
  coordinates_scratch_size()
  {
    return sizeof(double)
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  dndx_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * nodesPerElement
      * spatialDim;
  }

  // Face scratch depends on the face element class (FaceElement), whose SCS
  // points are the face integration points.
  template <typename FaceElement>
  static constexpr std::size_t
  face_dndx_scratch_size()
  {
    return sizeof(double)
      * FaceElement::numScsIp
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  area_vec_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * numIpInterfaces
      * spatialDim;
  }

  static constexpr std::size_t
  shape_fcn_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * nodesPerElement;
  }

  // Area vector of interface s served by ip: areav(ip, s, dim) =
  // w(ip, s) cof(J(ip)) A_ref(s), where A_ref(s) is the reference area vector
  // of face s, pointing from lrscv(ip, s, 0) toward lrscv(ip, s, 1), and
  // w(ip, s) = int_s N_ip dA / |A_ref(s)| (the faces are flat in the
  // reference tet). Exact on a straight-sided tet for a flux of degree 2.
  KOKKOS_FUNCTION
  static void determinant(
    const CoordinatesView& coordinates,
    const AreaVecView& areav)
  {
    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    const double areaRef[numIpInterfaces][spatialDim] = {
      @AREA_REF@};

    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    const double weight[numScsIp][numIpInterfaces] = {
      @WEIGHT@};

    for (int ip = 0; ip < numScsIp; ++ip) {

      double deriv[nodesPerElement][spatialDim];
      shape_fcn_derivatives(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        deriv);

      double J[spatialDim][spatialDim];
      detail::jacobian_3d<nodesPerElement>(coordinates, deriv, J);

      double cof[spatialDim][spatialDim];
      detail::cofactor_3d(J, cof);

      for (int s = 0; s < numIpInterfaces; ++s) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          double sum = 0.0;
          for (int ref = 0; ref < spatialDim; ++ref) {
            sum += cof[dim][ref] * areaRef[s][ref];
          }
          areav(ip, s, dim) = weight[ip][s] * sum;
        }
      }
    }
  }

  // Physical shape-function derivatives at the integration points (the
  // nodes): dndx(ip, node, dim).
  KOKKOS_FUNCTION
  static void grad_op(
    const CoordinatesView& coordinates,
    const DndxView& dndx)
  {
    for (int ip = 0; ip < numScsIp; ++ip) {

      double grad[nodesPerElement][spatialDim];

      grad_op_at(
        coordinates,
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        grad);

      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dndx(ip, node, dim) = grad[node][dim];
        }
      }
    }
  }

  // Shape functions evaluated at the integration points (ip_location); the
  // points are the nodes, so the table is the identity.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numScsIp; ++ip) {

      double shape[nodesPerElement];

      detail::tet10_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // Integration-point locations in the reference tet: the shared points are
  // the nodes.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    return node_location(ip, dim);
  }

  // lrscv: the left and right element node of interface s, i.e.
  // lrscv(ip, s, 0) is the left node and lrscv(ip, s, 1) the right node of
  // face s; the faces do not depend on ip.
  //
  //   s  0-23 : vertex control volume -> edge control volume (triangles)
  //   s 24-35 : edge control volume -> edge control volume (quads)
  //
  // The table is a local array, so this function is callable from device code.
  KOKKOS_FUNCTION
  static int lrscv(
    const int ip,
    const int s,
    const int side)
  {
    (void)ip;

    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    const int lrscvMap[numIpInterfaces][2] = {
      @LRSCV@};

    return lrscvMap[s][side];
  }

  // Reference node locations: node_location(node, dim) is the dim-th
  // reference coordinate of element node node (vertices, then edge midpoints
  // 4 = 0-1, 5 = 1-2, 6 = 2-0, 7 = 0-3, 8 = 1-3, 9 = 2-3).
  KOKKOS_FUNCTION
  static double node_location(
    const int node,
    const int dim)
  {
    const double nodeLoc[nodesPerElement][spatialDim] = {
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.5, 0.0},
      {0.0, 0.5, 0.0},
      {0.0, 0.0, 0.5},
      {0.5, 0.0, 0.5},
      {0.0, 0.5, 0.5}};

    return nodeLoc[node][dim];
  }

  // side_node_ordinal: the element node of face node faceNode on face
  // faceOrdinal (Exodus/STK side numbering). The face node order gives an
  // outward area vector. Every face is a Tri6.
  //
  //   face 0 : nodes 0 1 3 4 8 7      face 2 : nodes 0 3 2 7 9 6
  //   face 1 : nodes 1 2 3 5 9 8      face 3 : nodes 0 2 1 6 5 4
  KOKKOS_FUNCTION
  static int side_node_ordinal(
    const int faceOrdinal,
    const int faceNode)
  {
    const int sideNodes[numFaces][6] = {
      {0, 1, 3, 4, 8, 7},
      {1, 2, 3, 5, 9, 8},
      {0, 3, 2, 7, 9, 6},
      {0, 2, 1, 6, 5, 4}};

    return sideNodes[faceOrdinal][faceNode];
  }

  // face_ip_node: the element node that owns interface s of face
  // integration point ip.
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static int face_ip_node(
    const int faceOrdinal,
    const int ip,
    const int s)
  {
    return side_node_ordinal(faceOrdinal, FaceElement::ip_node(ip, s));
  }

  // face_ip_locations: the reference coordinates of the integration points of
  // face faceOrdinal, location[ip][dim], the face element's SCS points mapped
  // through the reference locations of the face's nodes.
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static void face_ip_locations(
    const int faceOrdinal,
    double location[FaceElement::numScsIp][spatialDim])
  {
    constexpr int numFaceIp = FaceElement::numScsIp;
    constexpr int nodesPerFace = FaceElement::nodesPerElement;

    double shapeData[numFaceIp * nodesPerFace];

    typename FaceElement::ShapeFcnView shape(
      shapeData,
      numFaceIp,
      nodesPerFace);

    FaceElement::shape_fcn(shape);

    for (int ip = 0; ip < numFaceIp; ++ip) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          sum +=
            shape(ip, faceNode)
            * node_location(side_node_ordinal(faceOrdinal, faceNode), dim);
        }
        location[ip][dim] = sum;
      }
    }
  }

  // Reference derivatives dN/dxi of the shape functions at the reference
  // point (xi, eta, zeta): deriv[node][reference direction].
  KOKKOS_FUNCTION
  static void shape_fcn_derivatives(
    const double xi,
    const double eta,
    const double zeta,
    double deriv[nodesPerElement][spatialDim])
  {
    detail::tet10_shape_function_derivatives(xi, eta, zeta, deriv);
  }

  // Physical shape-function derivatives at the reference point
  // (xi, eta, zeta) through the isoparametric Jacobian:
  // grad[node][dim] = sum_ref dN/dxi_ref * dxi_ref/dx_dim.
  KOKKOS_FUNCTION
  static void grad_op_at(
    const CoordinatesView& coordinates,
    const double xi,
    const double eta,
    const double zeta,
    double grad[nodesPerElement][spatialDim])
  {
    double deriv[nodesPerElement][spatialDim];
    shape_fcn_derivatives(xi, eta, zeta, deriv);

    double J[spatialDim][spatialDim];
    detail::jacobian_3d<nodesPerElement>(coordinates, deriv, J);

    // cof[dim][ref] = det(J) dxi_ref/dx_dim
    double cof[spatialDim][spatialDim];
    const double invDet = 1.0 / detail::cofactor_3d(J, cof);

    for (int node = 0; node < nodesPerElement; ++node) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int ref = 0; ref < spatialDim; ++ref) {
          sum += deriv[node][ref] * cof[dim][ref];
        }
        grad[node][dim] = sum * invDet;
      }
    }
  }

  // Physical shape-function derivatives at the integration points of face
  // faceOrdinal: dndx(face ip, node, dim).
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static void face_grad_op(
    const int faceOrdinal,
    const CoordinatesView& coordinates,
    const DndxView& dndx)
  {
    constexpr int numFaceIp = FaceElement::numScsIp;

    double location[numFaceIp][spatialDim];
    face_ip_locations<FaceElement>(faceOrdinal, location);

    for (int ip = 0; ip < numFaceIp; ++ip) {

      double grad[nodesPerElement][spatialDim];

      grad_op_at(
        coordinates,
        location[ip][0],
        location[ip][1],
        location[ip][2],
        grad);

      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dndx(ip, node, dim) = grad[node][dim];
        }
      }
    }
  }
};

} // namespace cvfem
} // namespace mare

#endif
)TEMPLATE";

const char* scvTemplate = R"TEMPLATE(/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TET10_SCV_ELEMENT_H
#define TET10_SCV_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Tet10 sub-control-volume (SCV) element on the quadratic dual mesh QFVS-2
// (Yang, Wang and Li):
@QFVS@
// A vertex control volume is 6 sub-tets and an edge control volume 12. The
// volumes are integrated with shared points, the 10 nodes: the integrand at
// each node is interpolated with the shape functions and integrated exactly
// over every control volume, so each ip serves all 10 volumes.

namespace mare{
namespace cvfem{

struct Tet10SCVElement
{
  static constexpr int nodesPerElement = 10;
  static constexpr int numScvIp        = 10;
  static constexpr int numIpVolumes    = 10;
  static constexpr int spatialDim      = 3;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Element coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape-function derivatives: [SCV integration point][node][dimension]
  using DndxView =
    Kokkos::View<
      double***,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // SCV volumes: [SCV integration point][volume]
  using ScvVolumeView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape functions at the SCV integration points: [SCV integration point][node]
  using ShapeFcnView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Scratch requirements are exposed independently.
  // An algorithm only allocates what it actually uses.
  static constexpr std::size_t
  coordinates_scratch_size()
  {
    return sizeof(double)
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  dndx_scratch_size()
  {
    return sizeof(double)
      * numScvIp
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  scv_volume_scratch_size()
  {
    return sizeof(double)
      * numScvIp
      * numIpVolumes;
  }

  static constexpr std::size_t
  shape_fcn_scratch_size()
  {
    return sizeof(double)
      * numScvIp
      * nodesPerElement;
  }

  // Volume s served by ip: scvVolume(ip, s) = W(s, ip) det J(ip), where
  // W(s, ip) = int_s N_ip dV in the reference tet. Exact on a straight-sided
  // tet for an integrand of degree 2.
  KOKKOS_FUNCTION
  static void determinant(
    const CoordinatesView& coordinates,
    const ScvVolumeView& scvVolume)
  {
    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    // weight[s][ip] = int_s N_ip dV
    const double weight[numIpVolumes][numScvIp] = {
      @WEIGHT@};

    for (int ip = 0; ip < numScvIp; ++ip) {

      double deriv[nodesPerElement][spatialDim];
      detail::tet10_shape_function_derivatives(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        deriv);

      double J[spatialDim][spatialDim];
      detail::jacobian_3d<nodesPerElement>(coordinates, deriv, J);

      double cof[spatialDim][spatialDim];
      const double detJ = detail::cofactor_3d(J, cof);

      for (int s = 0; s < numIpVolumes; ++s) {
        scvVolume(ip, s) = weight[s][ip] * detJ;
      }
    }
  }

  // Physical shape-function derivatives at the integration points (the
  // nodes): dndx(ip, node, dim).
  KOKKOS_FUNCTION
  static void grad_op(
    const CoordinatesView& coordinates,
    const DndxView& dndx)
  {
    for (int ip = 0; ip < numScvIp; ++ip) {

      double grad[nodesPerElement][spatialDim];

      grad_op_at(
        coordinates,
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        grad);

      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dndx(ip, node, dim) = grad[node][dim];
        }
      }
    }
  }

  // Shape functions evaluated at the integration points (ip_location); the
  // points are the nodes, so the table is the identity.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numScvIp; ++ip) {

      double shape[nodesPerElement];

      detail::tet10_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // Integration-point locations in the reference tet: the shared points are
  // the nodes.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    return node_location(ip, dim);
  }

  // Shape functions shifted to the nodes: the integration points are already
  // the nodes, so the table is the same as shape_fcn.
  KOKKOS_FUNCTION
  static void shifted_shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    shape_fcn(shapeFcn);
  }

  // Reference node locations: node_location(node, dim) is the dim-th
  // reference coordinate of element node node (vertices, then edge midpoints
  // 4 = 0-1, 5 = 1-2, 6 = 2-0, 7 = 0-3, 8 = 1-3, 9 = 2-3).
  KOKKOS_FUNCTION
  static double node_location(
    const int node,
    const int dim)
  {
    const double nodeLoc[nodesPerElement][spatialDim] = {
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.5, 0.0},
      {0.0, 0.5, 0.0},
      {0.0, 0.0, 0.5},
      {0.5, 0.0, 0.5},
      {0.0, 0.5, 0.5}};

    return nodeLoc[node][dim];
  }

  // ip_node: the element node of volume s of SCV integration point ip; volume
  // s is the control volume of node s.
  KOKKOS_FUNCTION
  static int ip_node(
    const int ip,
    const int s)
  {
    (void)ip;
    return s;
  }

  // Physical shape-function derivatives at the reference point
  // (xi, eta, zeta) through the isoparametric Jacobian:
  // grad[node][dim] = sum_ref dN/dxi_ref * dxi_ref/dx_dim.
  KOKKOS_FUNCTION
  static void grad_op_at(
    const CoordinatesView& coordinates,
    const double xi,
    const double eta,
    const double zeta,
    double grad[nodesPerElement][spatialDim])
  {
    double deriv[nodesPerElement][spatialDim];
    detail::tet10_shape_function_derivatives(xi, eta, zeta, deriv);

    double J[spatialDim][spatialDim];
    detail::jacobian_3d<nodesPerElement>(coordinates, deriv, J);

    // cof[dim][ref] = det(J) dxi_ref/dx_dim
    double cof[spatialDim][spatialDim];
    const double invDet = 1.0 / detail::cofactor_3d(J, cof);

    for (int node = 0; node < nodesPerElement; ++node) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int ref = 0; ref < spatialDim; ++ref) {
          sum += deriv[node][ref] * cof[dim][ref];
        }
        grad[node][dim] = sum * invDet;
      }
    }
  }
};

} // namespace cvfem
} // namespace mare

#endif
)TEMPLATE";

const char* triTemplate = R"TEMPLATE(/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TRI6_SCS_ELEMENT_H
#define TRI6_SCS_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Tri6 face element on the face partition of the quadratic dual mesh QFVS-2:
// a vertex owns the quad (vertex, two alpha edge points, its beta point) and an
// edge node the pentagon (two alpha points, two beta points, face centroid).
@QFVS@
// The 6 subfaces are integrated with shared points, the 6 nodes, so each ip
// serves all 6 interfaces.

namespace mare{
namespace cvfem{

struct Tri6SCSElement
{
  static constexpr int nodesPerElement = 6;
  static constexpr int numScsIp        = 6;
  static constexpr int numIpInterfaces = 6;
  static constexpr int spatialDim      = 3;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Face coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // SCS area vectors: [SCS integration point][interface][dimension]
  using AreaVecView =
    Kokkos::View<
      double***,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape functions at the SCS integration points: [SCS integration point][node]
  using ShapeFcnView =
    Kokkos::View<
      double**,
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Scratch requirements are exposed independently.
  // An algorithm only allocates what it actually uses.
  static constexpr std::size_t
  coordinates_scratch_size()
  {
    return sizeof(double)
      * nodesPerElement
      * spatialDim;
  }

  static constexpr std::size_t
  area_vec_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * numIpInterfaces
      * spatialDim;
  }

  static constexpr std::size_t
  shape_fcn_scratch_size()
  {
    return sizeof(double)
      * numScsIp
      * nodesPerElement;
  }

  // Area vector of subface s served by ip: areav(ip, s, dim) =
  // W(ip, s) (dx/dxi x dx/deta)(ip), where W(ip, s) = int_s N_ip dA in the
  // reference triangle. The area vector follows the right-hand rule on the
  // node order. Exact on a flat face for an integrand of degree 2.
  KOKKOS_FUNCTION
  static void determinant(
    const CoordinatesView& coordinates,
    const AreaVecView& areav)
  {
    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    const double weight[numScsIp][numIpInterfaces] = {
      @WEIGHT@};

    for (int ip = 0; ip < numScsIp; ++ip) {

      double deriv[nodesPerElement][2];
      detail::tri6_shape_function_derivatives(
        ip_location(ip, 0),
        ip_location(ip, 1),
        deriv);

      double dxdxi[spatialDim] = {};
      double dxdeta[spatialDim] = {};
      for (int node = 0; node < nodesPerElement; ++node) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          dxdxi[dim] += coordinates(node, dim) * deriv[node][0];
          dxdeta[dim] += coordinates(node, dim) * deriv[node][1];
        }
      }

      const double normal[spatialDim] = {
        dxdxi[1] * dxdeta[2] - dxdxi[2] * dxdeta[1],
        dxdxi[2] * dxdeta[0] - dxdxi[0] * dxdeta[2],
        dxdxi[0] * dxdeta[1] - dxdxi[1] * dxdeta[0]};

      for (int s = 0; s < numIpInterfaces; ++s) {
        for (int dim = 0; dim < spatialDim; ++dim) {
          areav(ip, s, dim) = weight[ip][s] * normal[dim];
        }
      }
    }
  }

  // Shape functions evaluated at the SCS integration points (ip_location);
  // the points are the nodes, so the table is the identity.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numScsIp; ++ip) {

      double shape[nodesPerElement];

      detail::tri6_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // ip_node: the face node that owns interface s of SCS integration point
  // ip; subface s belongs to node s.
  KOKKOS_FUNCTION
  static int ip_node(
    const int ip,
    const int s)
  {
    (void)ip;
    return s;
  }

  // area_sign: the sign of the area weight of interface s of integration point
  // ip; |areaVec(ip, s)| times it is the signed area magnitude.
  KOKKOS_FUNCTION
  static double area_sign(
    const int ip,
    const int s)
  {
    // Generated by tools/element_tables/generate_tet10_tables.cpp (design
    // document, "Computing the QFVS-2 tables"); do not edit by hand.
    const double sign[numScsIp][numIpInterfaces] = {
      @SIGN@};

    return sign[ip][s];
  }

  // Integration-point locations in the reference triangle (node 0 at the
  // origin, node 1 on the xi axis, node 2 on the eta axis): the shared points
  // are the nodes (vertices, then edge midpoints 3 = 0-1, 4 = 1-2, 5 = 2-0).
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    const double intgLoc[numScsIp][2] = {
      {0.0, 0.0},
      {1.0, 0.0},
      {0.0, 1.0},
      {0.5, 0.0},
      {0.5, 0.5},
      {0.0, 0.5}};

    return intgLoc[ip][dim];
  }
};

} // namespace cvfem
} // namespace mare

#endif
)TEMPLATE";

} // namespace

int main(int argc, char** argv)
{
  try {
    if (argc > 2) {
      std::cerr << "usage: generate_tet10_tables [output directory]\n";
      return 1;
    }
    const std::filesystem::path outDir =
      argc == 2 ? std::filesystem::path(argv[1])
                : std::filesystem::path(__FILE__).parent_path() / ".." / ".." / "include" / "element";

    // 1-2. parameters and points
    const Parameters p = qfvs2_parameters();
    const DualPoints tet{tetVertex, p};
    const DualPoints tri{triVertex, p};

    // 3. control volumes: scvWeight[s][ip] = int_s N_ip dV
    const auto cells = tet10_control_volumes(tet);
    std::vector<std::array<Real, 10>> scvWeight(10, std::array<Real, 10>{});
    Real totalWeight;
    for (int s = 0; s < 10; ++s)
      for (const auto& t : cells[s]) {
        const auto w = tet_integral(t, tet10_shape);
        for (int ip = 0; ip < 10; ++ip) scvWeight[s][ip] += w[ip];
      }
    for (const auto& row : scvWeight) for (const Real& w : row) totalWeight += w;
    require(abs(totalWeight - Real(1.0) / 6.0).to_double() < 1e-28, "volumes sum to the element");

    // 4. interfaces: areaRef[s], scsWeight[ip][s] = int_s N_ip dA / |A_ref(s)|
    const auto faces = tet10_interfaces(tet);
    std::vector<Vec> areaRef;
    std::vector<std::array<Real, 36>> scsWeight(10, std::array<Real, 36>{});
    for (std::size_t s = 0; s < faces.size(); ++s) {
      Vec av{};
      for (const auto& t : faces[s].triangles) av = av + Real(0.5) * cross(t[1] - t[0], t[2] - t[0]);
      for (const auto& t : faces[s].triangles) {
        const Vec n = cross(t[1] - t[0], t[2] - t[0]);
        require(norm(cross(n, av)).to_double() < 1e-28 * (norm(n) * norm(av)).to_double() + 1e-30,
                "planar interface");
      }
      const Vec dir = tet_node(faces[s].right) - tet_node(faces[s].left);
      if (dot(av, dir) < Real(0.0)) av = Real(-1.0) * av;
      require(dot(av, dir).to_double() > 1e-3 * (norm(av) * norm(dir)).to_double(), "interface orientation");
      std::array<Real, 10> w{};
      for (const auto& t : faces[s].triangles) {
        const auto wt = triangle_integral(t, tet10_shape);
        for (int ip = 0; ip < 10; ++ip) w[ip] += wt[ip];
      }
      Real column;
      const Real area = norm(av);
      for (int ip = 0; ip < 10; ++ip) {
        scsWeight[ip][s] = w[ip] / area;
        column += scsWeight[ip][s];
      }
      require(abs(column - 1.0).to_double() < 1e-28, "interface weights sum to 1");
      areaRef.push_back(av);
    }

    // 5. closure and divergence-theorem checks for T = g.x + 1/2 x.H.x
    const auto pieces = tet10_boundary_pieces(tet);
    std::mt19937 rng(1);
    std::normal_distribution<double> normal;
    Real H[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j <= i; ++j) H[i][j] = H[j][i] = Real(normal(rng));
    const Vec g{Real(normal(rng)), Real(normal(rng)), Real(normal(rng))};
    auto gradT = [&](const Vec& x) {
      Vec r = g;
      for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r[i] += H[i][j] * x[j];
      return r;
    };
    for (int cv = 0; cv < 10; ++cv) {
      Vec closure{};
      Real flux;
      for (std::size_t s = 0; s < faces.size(); ++s) {
        Real f;
        for (int ip = 0; ip < 10; ++ip) f += scsWeight[ip][s] * dot(gradT(tet_node(ip)), areaRef[s]);
        if (faces[s].left == cv) { closure = closure + areaRef[s]; flux += f; }
        if (faces[s].right == cv) { closure = closure - areaRef[s]; flux = flux - f; }
      }
      for (const auto& [node, tris] : pieces) {
        if (node != cv) continue;
        for (const auto& t : tris) {
          Vec av = Real(0.5) * cross(t[1] - t[0], t[2] - t[0]);
          if (dot(av, t[0] - tetCentroid) < Real(0.0)) av = Real(-1.0) * av;
          closure = closure + av;
          const Vec unit = av / norm(av);
          flux += triangle_integral(t, [&](const Vec& x) { return std::array<Real, 1>{dot(gradT(x), unit)}; })[0];
        }
      }
      Real vol;
      for (const auto& t : cells[cv]) vol += tet_volume(t);
      require(norm(closure).to_double() < 1e-28, "closure of control volume " + std::to_string(cv));
      require(abs(flux - (H[0][0] + H[1][1] + H[2][2]) * vol).to_double() < 1e-28,
              "divergence theorem on control volume " + std::to_string(cv));
    }

    // 6. Tri6 face: triWeight[ip][s] = int_s N_ip dA
    const auto sub = tri6_subfaces(tri);
    std::vector<std::array<Real, 6>> triWeight(6, std::array<Real, 6>{});
    Real triTotal;
    for (int s = 0; s < 6; ++s)
      for (const auto& t : sub[s]) {
        const auto w = triangle_integral(t, tri6_shape);
        for (int ip = 0; ip < 6; ++ip) triWeight[ip][s] += w[ip];
      }
    for (const auto& row : triWeight) for (const Real& w : row) triTotal += w;
    require(abs(triTotal - 0.5).to_double() < 1e-28, "face weights sum to the triangle");

    // 7. headers
    const std::string qfvs = "//   alpha = 1/2 - sqrt(3)/6, beta = " + shortest(p.beta) + ", gamma = " + shortest(p.gamma);
    std::vector<std::array<Real, 2>> lrscv;
    for (const auto& f : faces) lrscv.push_back({Real(f.left), Real(f.right)});

    std::string scs = scsTemplate;
    replace_once(scs, "@QFVS@", qfvs);
    replace_once(scs, "@AREA_REF@", rows_text(areaRef, format_double));
    replace_once(scs, "@WEIGHT@", rows_text(scsWeight, format_double));
    replace_once(scs, "@LRSCV@", rows_text(lrscv, node_text));

    std::string scv = scvTemplate;
    replace_once(scv, "@QFVS@", qfvs);
    replace_once(scv, "@WEIGHT@", rows_text(scvWeight, format_double));

    std::string tri6 = triTemplate;
    replace_once(tri6, "@QFVS@", qfvs);
    replace_once(tri6, "@WEIGHT@", rows_text(triWeight, format_double));
    replace_once(tri6, "@SIGN@", rows_text(triWeight, sign_text));

    const std::pair<const char*, const std::string*> files[3] = {
      {"Tet10SCSElement.h", &scs}, {"Tet10SCVElement.h", &scv}, {"Tri6SCSElement.h", &tri6}};
    for (const auto& [name, text] : files) {
      std::ofstream out(outDir / name);
      require(bool(out), std::string("cannot write ") + name);
      out << *text;
    }

    Real vertexVolume;
    Real edgeVolume;
    for (int ip = 0; ip < 10; ++ip) {
      vertexVolume += scvWeight[0][ip];
      edgeVolume += scvWeight[4][ip];
    }
    std::cout << "alpha " << shortest(p.alpha) << ", beta " << shortest(p.beta) << ", gamma " << shortest(p.gamma)
              << "\nvertex volume " << 6.0 * vertexVolume.to_double() << " and edge volume "
              << 6.0 * edgeVolume.to_double() << " of the element; checks passed\nwritten to "
              << outDir.string() << "\n";
  }
  catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
