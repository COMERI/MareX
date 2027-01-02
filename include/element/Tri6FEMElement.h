/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TRI6_FEM_ELEMENT_H
#define TRI6_FEM_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Galerkin Tri6 face element with a 7-point quadrature rule, exact for degree 5.
// Shape functions and area vectors (the quadrature weight times the outward normal
// of the surface element) are given at the points.

namespace mare{
namespace fem{

struct Tri6FEMElement
{
  static constexpr int nodesPerElement = 6;
  static constexpr int numIp           = 7;
  static constexpr int spatialDim      = 3;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Face coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double[nodesPerElement][spatialDim],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Area vectors: [integration point][dimension]
  using AreaVecView =
    Kokkos::View<
      double[numIp][spatialDim],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape functions at the integration points: [integration point][node]
  using ShapeFcnView =
    Kokkos::View<
      double[numIp][nodesPerElement],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Scratch requirements are exposed independently.
  // An algorithm only allocates what it actually uses. shmem_size() includes
  // the padding that thread_scratch needs.
  static std::size_t
  coordinates_scratch_size()
  {
    return CoordinatesView::shmem_size();
  }

  static std::size_t
  area_vec_scratch_size()
  {
    return AreaVecView::shmem_size();
  }

  static std::size_t
  shape_fcn_scratch_size()
  {
    return ShapeFcnView::shmem_size();
  }

  // Shape functions at the integration points.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numIp; ++ip) {

      double shape[nodesPerElement];

      cvfem::detail::tri6_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // Area vector at each integration point, weight (dx/dxi x dx/deta): along the
  // normal given by the right-hand rule on the node order.
  KOKKOS_FUNCTION
  static void determinant(
    const CoordinatesView& coordinates,
    const AreaVecView& areaVec)
  {
    for (int ip = 0; ip < numIp; ++ip) {

      double deriv[nodesPerElement][2];
      cvfem::detail::tri6_shape_function_derivatives(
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

      const double weight = ip_weight(ip);
      areaVec(ip, 0) =
        weight * (dxdxi[1] * dxdeta[2] - dxdxi[2] * dxdeta[1]);
      areaVec(ip, 1) =
        weight * (dxdxi[2] * dxdeta[0] - dxdxi[0] * dxdeta[2]);
      areaVec(ip, 2) =
        weight * (dxdxi[0] * dxdeta[1] - dxdxi[1] * dxdeta[0]);
    }
  }

  // Integration-point locations in the reference triangle.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    constexpr double a = 1.0 / 3.0;
    constexpr double b = 0.101286507323456;
    constexpr double c = 0.797426985353087;
    constexpr double d = 0.470142064105115;
    constexpr double e = 0.059715871789770;

    const double location[numIp][2] = {
      {a, a},
      {b, b},
      {c, b},
      {b, c},
      {d, d},
      {e, d},
      {d, e}};

    return location[ip][dim];
  }

  // Quadrature weights; their sum is the reference area, 1/2.
  KOKKOS_FUNCTION
  static double ip_weight(
    const int ip)
  {
    const double weight[numIp] = {
      0.1125,
      0.0629695902724135, 0.0629695902724135, 0.0629695902724135,
      0.066197076394253, 0.066197076394253, 0.066197076394253};

    return weight[ip];
  }
};

} // namespace fem
} // namespace mare

#endif
