/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TET10_FEM_ELEMENT_H
#define TET10_FEM_ELEMENT_H

#include "element/GeometryFunctions.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpTypes.hpp>

#include <cstddef>

// Galerkin Tet10 element with a 16-point quadrature rule, exact for degree 4, so the
// mass matrix of a straight-sided element is exact: 4 points near the vertices and
// 12 inside. Shape functions, their derivatives and the quadrature weight times
// det J are given at the points.

namespace mare{
namespace fem{

struct Tet10FEMElement
{
  static constexpr int nodesPerElement = 10;
  static constexpr int numIp           = 16;
  static constexpr int spatialDim      = 3;
  static constexpr int numFaces        = 4;

  using ExecSpace =
    stk::ngp::ExecSpace;

  using ScratchSpace =
    typename ExecSpace::scratch_memory_space;

  // Element coordinates: [node][dimension]
  using CoordinatesView =
    Kokkos::View<
      double[nodesPerElement][spatialDim],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape-function derivatives: [integration point][node][dimension]
  using DndxView =
    Kokkos::View<
      double[numIp][nodesPerElement][spatialDim],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Shape-function derivatives at the integration points of a boundary face of
  // class FaceElement, for face_grad_op: [face integration point][node][dimension]
  template <typename FaceElement>
  using FaceDndxView =
    Kokkos::View<
      double[FaceElement::numIp][nodesPerElement][spatialDim],
      Kokkos::LayoutRight,
      ScratchSpace,
      Kokkos::MemoryTraits<
        Kokkos::Unmanaged>>;

  // Quadrature weight times det J: [integration point]
  using DetJWeightView =
    Kokkos::View<
      double[numIp],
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
  dndx_scratch_size()
  {
    return DndxView::shmem_size();
  }

  static std::size_t
  det_j_weight_scratch_size()
  {
    return DetJWeightView::shmem_size();
  }

  static std::size_t
  shape_fcn_scratch_size()
  {
    return ShapeFcnView::shmem_size();
  }

  template <typename FaceElement>
  static std::size_t
  face_dndx_scratch_size()
  {
    return FaceDndxView<FaceElement>::shmem_size();
  }

  // Shape functions at the integration points.
  KOKKOS_FUNCTION
  static void shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    for (int ip = 0; ip < numIp; ++ip) {

      double shape[nodesPerElement];

      cvfem::detail::tet10_shape_functions(
        ip_location(ip, 0),
        ip_location(ip, 1),
        ip_location(ip, 2),
        shape);

      for (int node = 0; node < nodesPerElement; ++node) {
        shapeFcn(ip, node) = shape[node];
      }
    }
  }

  // The same table: a Tet10 mass matrix is not lumped (its row sums are negative at
  // the vertices).
  KOKKOS_FUNCTION
  static void shifted_shape_fcn(
    const ShapeFcnView& shapeFcn)
  {
    shape_fcn(shapeFcn);
  }

  // Shape-function derivatives dndx(ip, node, dim), and the quadrature weight times
  // det J, at the integration points.
  KOKKOS_FUNCTION
  static void grad_op(
    const CoordinatesView& coordinates,
    const DndxView& dndx,
    const DetJWeightView& detJWeight)
  {
    for (int ip = 0; ip < numIp; ++ip) {

      const double detJ =
        grad_op_at(
          coordinates,
          ip_location(ip, 0),
          ip_location(ip, 1),
          ip_location(ip, 2),
          ip,
          dndx);

      detJWeight(ip) = ip_weight(ip) * detJ;
    }
  }

  // Shape-function derivatives of the element at the integration points of face
  // faceOrdinal: dndx(face ip, element node, dim).
  template <typename FaceElement>
  KOKKOS_FUNCTION
  static void face_grad_op(
    const int faceOrdinal,
    const CoordinatesView& coordinates,
    const FaceDndxView<FaceElement>& dndx)
  {
    for (int ip = 0; ip < FaceElement::numIp; ++ip) {

      // Face point in the element: the face's vertices weighted with the
      // barycentric coordinates of the point.
      const double xi = FaceElement::ip_location(ip, 0);
      const double eta = FaceElement::ip_location(ip, 1);
      const double L[3] = {1.0 - xi - eta, xi, eta};

      double location[spatialDim] = {};
      for (int vertex = 0; vertex < 3; ++vertex) {
        const int node = side_node_ordinal(faceOrdinal, vertex);
        for (int dim = 0; dim < spatialDim; ++dim) {
          location[dim] += L[vertex] * (node == dim + 1 ? 1.0 : 0.0);
        }
      }

      grad_op_at(
        coordinates, location[0], location[1], location[2], ip, dndx);
    }
  }

  // side_node_ordinal: the element node of face node faceNode on face
  // faceOrdinal (Exodus/STK side numbering). The face node order gives an
  // outward area vector. Every face is a Tri6.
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

  // Node locations in the reference tet.
  KOKKOS_FUNCTION
  static double node_location(
    const int node,
    const int dim)
  {
    const double location[nodesPerElement][spatialDim] = {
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

    return location[node][dim];
  }

  // Integration-point locations in the reference tet.
  KOKKOS_FUNCTION
  static double ip_location(
    const int ip,
    const int dim)
  {
    constexpr double a = 0.7716429020672371;
    constexpr double b = 0.07611903264425430;
    constexpr double c = 0.4042339134672644;
    constexpr double d = 0.07183164526766925;
    constexpr double e = 0.1197005277978019;

    const double location[numIp][spatialDim] = {
      {a, b, b},
      {b, a, b},
      {b, b, a},
      {b, b, b},
      {c, d, e},
      {c, e, d},
      {e, d, c},
      {e, c, d},
      {d, e, c},
      {d, c, e},
      {c, d, c},
      {d, c, c},
      {c, c, d},
      {e, c, c},
      {c, e, c},
      {c, c, e}};

    return location[ip][dim];
  }

  // Quadrature weights; their sum is the reference volume, 1/6.
  KOKKOS_FUNCTION
  static double ip_weight(
    const int ip)
  {
    return ip < 4 ? 8.395632350020469e-03 : 1.109034477221540e-02;
  }

private:

  // Derivatives dndx(ip, node, dim) at the reference point (xi, eta, zeta) through
  // the isoparametric Jacobian; returns det J.
  KOKKOS_FUNCTION
  static double grad_op_at(
    const CoordinatesView& coordinates,
    const double xi,
    const double eta,
    const double zeta,
    const int ip,
    const auto& dndx)
  {
    double deriv[nodesPerElement][spatialDim];
    cvfem::detail::tet10_shape_function_derivatives(xi, eta, zeta, deriv);

    double J[spatialDim][spatialDim];
    cvfem::detail::jacobian_3d<nodesPerElement>(coordinates, deriv, J);

    // cof[dim][ref] = det(J) dxi_ref/dx_dim
    double cof[spatialDim][spatialDim];
    const double detJ = cvfem::detail::cofactor_3d(J, cof);

    for (int node = 0; node < nodesPerElement; ++node) {
      for (int dim = 0; dim < spatialDim; ++dim) {
        double sum = 0.0;
        for (int ref = 0; ref < spatialDim; ++ref) {
          sum += cof[dim][ref] * deriv[node][ref];
        }
        dndx(ip, node, dim) = sum / detJ;
      }
    }

    return detJ;
  }
};

} // namespace fem
} // namespace mare

#endif
