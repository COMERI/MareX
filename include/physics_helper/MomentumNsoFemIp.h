/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_NSO_FEM_IP_H
#define MOMENTUM_NSO_FEM_IP_H

#include "physics_helper/MomentumNsoIp.h"

#include <Kokkos_Core.hpp>

namespace mare{

// Galerkin nonlinear stabilization operator dw/dx_i nu_k gUpper_ij du_k/dx_j of
// momentum at one quadrature point, added to the element lhs and rhs (row node i,
// component a at i spatialDim + a), with nu_k of momentum_nso_viscosity_ip, held
// fixed in the lhs.
template <typename Element, typename ShapeFcnView, typename DndxView,
          typename DetJWeightView>
KOKKOS_INLINE_FUNCTION
void momentum_nso_fem_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const DetJWeightView& detJWeight,
  const double* nodalDensity,
  const double* nodalVelocity,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  double nu[nDim];
  double gUpper[3][3];
  momentum_nso_viscosity_ip<Element>(
    ip, shapeFcn, dndx, nodalDensity, nodalVelocity, nu, gUpper);

  for (int ir = 0; ir < nodesPerElement; ++ir) {

    // dw/dx_i gUpper_ij, times the volume.
    double gDwdx[nDim] = {};
    for (int j = 0; j < nDim; ++j) {
      for (int i = 0; i < nDim; ++i) {
        gDwdx[j] += dndx(ip, ir, i) * gUpper[i][j] * detJWeight(ip);
      }
    }

    for (int ic = 0; ic < nodesPerElement; ++ic) {

      double gDwdxDotDn = 0.0;
      for (int j = 0; j < nDim; ++j) {
        gDwdxDotDn += gDwdx[j] * dndx(ip, ic, j);
      }

      for (int k = 0; k < nDim; ++k) {
        const int row = ir * nDim + k;
        const int col = ic * nDim + k;
        const double lhsfac = nu[k] * gDwdxDotDn;
        lhs[row * numRows + col] += lhsfac;
        rhs[row] -= lhsfac * nodalVelocity[col];
      }
    }
  }
}

} // namespace mare

#endif
