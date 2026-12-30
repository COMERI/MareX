/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "element/TopologyTraits.h"

#include <Kokkos_Core.hpp>

#include <stk_util/parallel/Parallel.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>

// Single-element checks of the SCS, SCV and face element classes on a
// straight-sided tet (one device thread, no mesh):
//   volume:   the control volumes sum to the element volume;
//   closure:  each control volume's interior and boundary area vectors sum to
//             zero;
//   exact:    for T quadratic (Tet10) or linear (Tet4), the outward flux
//             grad T . A of each control volume equals lap T times its volume
//             (divergence theorem through dndx, areaVec, face_grad_op and the
//             face area vectors).

namespace{

using ExecSpace = stk::ngp::ExecSpace;

struct Errors
{
  double volume;
  double closure;
  double exact;
  double cvFraction[2];
};

// Vertex coordinates of a general straight-sided tet; edge nodes at the edge
// midpoints, in the Exodus/STK order 4 = 0-1, 5 = 1-2, 6 = 2-0, 7 = 0-3,
// 8 = 1-3, 9 = 2-3.
KOKKOS_INLINE_FUNCTION
void tet_coordinates(double x[10][3])
{
  const double v[4][3] = {
    {0.1, 0.2, -0.3},
    {1.3, 0.1, 0.2},
    {0.2, 1.1, 0.4},
    {0.3, 0.2, 0.9}};
  const int edge[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

  for (int n = 0; n < 4; ++n) {
    for (int d = 0; d < 3; ++d) {
      x[n][d] = v[n][d];
    }
  }
  for (int e = 0; e < 6; ++e) {
    for (int d = 0; d < 3; ++d) {
      x[4 + e][d] = 0.5 * (v[edge[e][0]][d] + v[edge[e][1]][d]);
    }
  }
}

// T = g.x + 1/2 x.H.x (H scaled by hScale), its gradient and Laplacian.
KOKKOS_INLINE_FUNCTION
double quadratic(const double x[3], const double hScale, double grad[3], double& lap)
{
  const double g[3] = {0.3, -1.2, 0.7};
  const double H[3][3] = {{1.1, 0.4, -0.2}, {0.4, -0.6, 0.5}, {-0.2, 0.5, 0.8}};

  double t = 0.0;
  lap = 0.0;
  for (int i = 0; i < 3; ++i) {
    grad[i] = g[i];
    t += g[i] * x[i];
    for (int j = 0; j < 3; ++j) {
      grad[i] += hScale * H[i][j] * x[j];
      t += 0.5 * hScale * x[i] * H[i][j] * x[j];
    }
    lap += hScale * H[i][i];
  }
  return t;
}

template <typename ElemTraits, typename FaceTraits>
Errors check_element(const double hScale)
{
  using Scs = typename ElemTraits::Scs;
  using Scv = typename ElemTraits::Scv;
  using Face = typename FaceTraits::Scs;

  constexpr int n = Scs::nodesPerElement;
  constexpr int nFace = Face::nodesPerElement;

  Kokkos::View<Errors*, ExecSpace::memory_space> result("result", 1);

  Kokkos::parallel_for(
    Kokkos::RangePolicy<ExecSpace>(0, 1),
    KOKKOS_LAMBDA(const int) {

      double x[10][3];
      tet_coordinates(x);

      double coordData[n * 3];
      typename Scs::CoordinatesView coordinates(coordData, n, 3);
      for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
          coordinates(i, d) = x[i][d];
        }
      }

      // Nodal T and the exact Laplacian.
      double nodalT[n];
      double lap = 0.0;
      for (int i = 0; i < n; ++i) {
        double grad[3];
        nodalT[i] = quadratic(x[i], hScale, grad, lap);
      }

      // Control volumes.
      double volData[Scv::numScvIp * Scv::numIpVolumes];
      typename Scv::ScvVolumeView scvVolume(volData, Scv::numScvIp, Scv::numIpVolumes);
      Scv::determinant(coordinates, scvVolume);

      double cvVolume[n] = {};
      for (int ip = 0; ip < Scv::numScvIp; ++ip) {
        for (int s = 0; s < Scv::numIpVolumes; ++s) {
          cvVolume[Scv::ip_node(ip, s)] += scvVolume(ip, s);
        }
      }

      double e1[3], e2[3], e3[3];
      for (int d = 0; d < 3; ++d) {
        e1[d] = x[1][d] - x[0][d];
        e2[d] = x[2][d] - x[0][d];
        e3[d] = x[3][d] - x[0][d];
      }
      const double elemVolume =
        (e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
         - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
         + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])) / 6.0;

      double sumVolume = 0.0;
      for (int i = 0; i < n; ++i) {
        sumVolume += cvVolume[i];
      }

      // Interior SCS: area vectors and fluxes out of each control volume.
      double areaData[Scs::numScsIp * Scs::numIpInterfaces * 3];
      typename Scs::AreaVecView areaVec(areaData, Scs::numScsIp, Scs::numIpInterfaces, 3);
      Scs::determinant(coordinates, areaVec);

      double dndxData[Scs::numScsIp * n * 3];
      typename Scs::DndxView dndx(dndxData, Scs::numScsIp, n, 3);
      Scs::grad_op(coordinates, dndx);

      double closure[n][3] = {};
      double flux[n] = {};
      for (int ip = 0; ip < Scs::numScsIp; ++ip) {
        double gradT[3] = {};
        for (int i = 0; i < n; ++i) {
          for (int d = 0; d < 3; ++d) {
            gradT[d] += dndx(ip, i, d) * nodalT[i];
          }
        }
        for (int s = 0; s < Scs::numIpInterfaces; ++s) {
          const int il = Scs::lrscv(ip, s, 0);
          const int ir = Scs::lrscv(ip, s, 1);
          for (int d = 0; d < 3; ++d) {
            closure[il][d] += areaVec(ip, s, d);
            closure[ir][d] -= areaVec(ip, s, d);
            flux[il] += gradT[d] * areaVec(ip, s, d);
            flux[ir] -= gradT[d] * areaVec(ip, s, d);
          }
        }
      }

      // Boundary faces: outward area vectors and fluxes.
      double faceCoordData[nFace * 3];
      typename Face::CoordinatesView faceCoordinates(faceCoordData, nFace, 3);
      double faceAreaData[Face::numScsIp * Face::numIpInterfaces * 3];
      typename Face::AreaVecView faceAreaVec(faceAreaData, Face::numScsIp, Face::numIpInterfaces, 3);
      double faceDndxData[Face::numScsIp * n * 3];
      typename Scs::template FaceDndxView<Face> faceDndx(faceDndxData, Face::numScsIp, n, 3);

      for (int face = 0; face < Scs::numFaces; ++face) {
        for (int j = 0; j < nFace; ++j) {
          for (int d = 0; d < 3; ++d) {
            faceCoordinates(j, d) = coordinates(Scs::side_node_ordinal(face, j), d);
          }
        }
        Face::determinant(faceCoordinates, faceAreaVec);
        Scs::template face_grad_op<Face>(face, coordinates, faceDndx);

        for (int ip = 0; ip < Face::numScsIp; ++ip) {
          double gradT[3] = {};
          for (int i = 0; i < n; ++i) {
            for (int d = 0; d < 3; ++d) {
              gradT[d] += faceDndx(ip, i, d) * nodalT[i];
            }
          }
          for (int s = 0; s < Face::numIpInterfaces; ++s) {
            const int node = Scs::template face_ip_node<Face>(face, ip, s);
            for (int d = 0; d < 3; ++d) {
              closure[node][d] += faceAreaVec(ip, s, d);
              flux[node] += gradT[d] * faceAreaVec(ip, s, d);
            }
          }
        }
      }

      const double area = Kokkos::cbrt(elemVolume) * Kokkos::cbrt(elemVolume);

      Errors err{};
      err.volume = Kokkos::fabs(sumVolume - elemVolume) / elemVolume;
      for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
          err.closure = Kokkos::fmax(err.closure, Kokkos::fabs(closure[i][d]) / area);
        }
        err.exact = Kokkos::fmax(err.exact, Kokkos::fabs(flux[i] - lap * cvVolume[i]) / elemVolume);
      }
      err.cvFraction[0] = cvVolume[0] / elemVolume;
      err.cvFraction[1] = cvVolume[n - 1] / elemVolume;

      result(0) = err;
    });

  auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result);
  return host(0);
}

int report(
  const char* name,
  const Errors& err,
  const double vertexFraction,
  const double lastFraction)
{
  const double tol = 1.0e-13;
  const bool pass =
    err.volume < tol && err.closure < tol && err.exact < tol
    && std::fabs(err.cvFraction[0] - vertexFraction) < 1.0e-12
    && std::fabs(err.cvFraction[1] - lastFraction) < 1.0e-12;

  std::cout << std::scientific << std::setprecision(3)
            << name << ": volume " << err.volume
            << ", closure " << err.closure
            << ", exact " << err.exact
            << ", vertex CV " << err.cvFraction[0]
            << ", last CV " << err.cvFraction[1]
            << (pass ? "  PASS" : "  FAIL") << std::endl;

  return pass ? 0 : 1;
}

} // namespace

int
main(int argc, char** argv)
{
  stk::parallel_machine_init(&argc, &argv);
  Kokkos::initialize(argc, argv);

  int result = 0;
  {
    // Tet4: linear T is exact; control volumes are a quarter each.
    result += report(
      "Tet4:Tri3",
      check_element<mare::Tet4Traits, mare::Tri3Traits>(0.0),
      0.25, 0.25);

    // Tet10 (QFVS-2): quadratic T is exact; vertex and edge control volumes
    // hold 0.264% and 16.49% of the element.
    result += report(
      "Tet10:Tri6",
      check_element<mare::Tet10Traits, mare::Tri6Traits>(1.0),
      0.002643842361166651, 0.16490410509255551);
  }

  Kokkos::finalize();
  stk::parallel_machine_finalize();

  return result;
}
