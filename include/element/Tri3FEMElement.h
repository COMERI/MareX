/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TRI3_FEM_ELEMENT_H
#define TRI3_FEM_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Galerkin Tri3 face element with a 3-point quadrature rule, exact for degree 2.
// Shape functions and area vectors (the quadrature weight times the outward normal
// of the surface element) are given at the points.

namespace mare{
namespace fem{

struct Tri3FEMElement
{
  static constexpr int nodesPerElement = 3;
  static constexpr int numIp           = 3;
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

      cvfem::detail::tri3_shape_functions(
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
    double area[spatialDim];
    cvfem::detail::tri3_area_vector(coordinates, area);

    // The weights sum to 1/2 and dx/dxi x dx/deta is twice the area vector.
    for (int ip = 0; ip < numIp; ++ip) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        areaVec(ip, dim) = 2.0 * ip_weight(ip) * area[dim];
      }
    }
  }

  // Integration-point locations in the reference triangle.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    constexpr double a = 2.0 / 3.0;
    constexpr double b = 1.0 / 6.0;

    const double location[numIp][2] = {
      {b, b},
      {a, b},
      {b, a}};

    return location[ip][dim];
  }

  // Quadrature weights; their sum is the reference area, 1/2.
  KOKKOS_FUNCTION
  static double ip_weight(
    const int /*ip*/)
  {
    return 1.0 / 6.0;
  }
};

} // namespace fem
} // namespace mare

#endif
