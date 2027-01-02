/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_ADVECTION_FEM_IP_H
#define MOMENTUM_ADVECTION_FEM_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Galerkin advection -dw/dx_j m_j u_i at one quadrature point, added to the element
// lhs and rhs (row node i, component a at i spatialDim + a); the mass flux m_j is
// held fixed.
template <typename Element, typename ShapeFcnView, typename DndxView,
          typename DetJWeightView>
KOKKOS_INLINE_FUNCTION
void momentum_advection_fem_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const DetJWeightView& detJWeight,
  const double* massFlux,
  const double* nodalVelocity,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  // Velocity at the ip.
  double uIp[nDim] = {};
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    for (int i = 0; i < nDim; ++i) {
      uIp[i] += r * nodalVelocity[ic * nDim + i];
    }
  }

  for (int ir = 0; ir < nodesPerElement; ++ir) {

    // -dw/dx_j m_j, times the volume.
    double fac = 0.0;
    for (int j = 0; j < nDim; ++j) {
      fac -= dndx(ip, ir, j) * massFlux[j] * detJWeight(ip);
    }

    for (int i = 0; i < nDim; ++i) {
      const int row = ir * nDim + i;
      for (int ic = 0; ic < nodesPerElement; ++ic) {
        lhs[row * numRows + ic * nDim + i] += fac * shapeFcn(ip, ic);
      }
      rhs[row] -= fac * uIp[i];
    }
  }
}

} // namespace mare

#endif
