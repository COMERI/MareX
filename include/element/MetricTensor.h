/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef METRIC_TENSOR_H
#define METRIC_TENSOR_H

#include <Kokkos_Core.hpp>

namespace mare{

// Covariant and contravariant metric tensors of a tetrahedron at one ip,
//   gLower_ij = sum_a dL_a/dx_i dL_a/dx_j,  gUpper = gLower^-1,
// over the four barycentric coordinates L_a, so they do not depend on the node
// order. For a regular tetrahedron of edge h: gLower = 2/h^2 I, gUpper = h^2/2 I.
template <typename Element, typename DndxView>
KOKKOS_INLINE_FUNCTION
void metric_tensor(
  const int ip,
  const DndxView& dndx,
  double gUpper[3][3],
  double gLower[3][3])
{
  static_assert(Element::nodesPerElement == 4 || Element::nodesPerElement == 10,
                "metric_tensor: tetrahedra only");

  // dL_a/dx_j; L_0 to L_2 are the reference coordinates, L_3 = 1 - their sum.
  double dLdx[4][3] = {};
  for (int ic = 0; ic < Element::nodesPerElement; ++ic) {
    for (int a = 0; a < 3; ++a) {
      for (int j = 0; j < 3; ++j) {
        const double value = Element::node_location(ic, a) * dndx(ip, ic, j);
        dLdx[a][j] += value;
        dLdx[3][j] -= value;
      }
    }
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      gLower[i][j] = 0.0;
      for (int a = 0; a < 4; ++a) {
        gLower[i][j] += dLdx[a][i] * dLdx[a][j];
      }
    }
  }

  // Inverse of a symmetric 3x3 matrix from its cofactors.
  double cofactor[3][3];
  for (int i = 0; i < 3; ++i) {
    const int i1 = (i + 1) % 3;
    const int i2 = (i + 2) % 3;
    for (int j = 0; j < 3; ++j) {
      const int j1 = (j + 1) % 3;
      const int j2 = (j + 2) % 3;
      cofactor[i][j] =
        gLower[i1][j1] * gLower[i2][j2] - gLower[i1][j2] * gLower[i2][j1];
    }
  }
  const double det = gLower[0][0] * cofactor[0][0]
    + gLower[0][1] * cofactor[0][1] + gLower[0][2] * cofactor[0][2];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      gUpper[i][j] = cofactor[i][j] / det;
    }
  }
}

} // namespace mare

#endif
