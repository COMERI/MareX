/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_PSTAB_FEM_IP_H
#define MOMENTUM_PSTAB_FEM_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Galerkin w tau (dp/dx_j - G_j p) du_i/dx_j at one quadrature point, added to the
// element lhs and rhs (row node i, component a at i spatialDim + a).
template <typename Element, typename ShapeFcnView, typename DndxView,
          typename DetJWeightView>
KOKKOS_INLINE_FUNCTION
void momentum_pstab_fem_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const DetJWeightView& detJWeight,
  const double tau,
  const double* nodalPressure,
  const double* nodalGjp,
  const double* nodalVelocity,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  // tau (dp/dx_j - G_j p)
  double pstab[nDim] = {};
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    for (int j = 0; j < nDim; ++j) {
      pstab[j] += tau * (dndx(ip, ic, j) * nodalPressure[ic]
                         - shapeFcn(ip, ic) * nodalGjp[ic * nDim + j]);
    }
  }

  for (int ic = 0; ic < nodesPerElement; ++ic) {

    // tau (dp/dx_j - G_j p) dN_ic/dx_j
    double pstabDndx = 0.0;
    for (int j = 0; j < nDim; ++j) {
      pstabDndx += pstab[j] * dndx(ip, ic, j);
    }

    for (int ir = 0; ir < nodesPerElement; ++ir) {
      const double fac = shapeFcn(ip, ir) * detJWeight(ip) * pstabDndx;
      for (int i = 0; i < nDim; ++i) {
        const int row = ir * nDim + i;
        lhs[row * numRows + ic * nDim + i] += fac;
        rhs[row] -= fac * nodalVelocity[ic * nDim + i];
      }
    }
  }
}

} // namespace mare

#endif
