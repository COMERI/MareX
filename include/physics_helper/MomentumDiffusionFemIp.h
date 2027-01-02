/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_DIFFUSION_FEM_IP_H
#define MOMENTUM_DIFFUSION_FEM_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Galerkin viscous stress dw/dx_j tau_ij at one quadrature point, added to the
// element lhs and rhs (row node i, component a at i spatialDim + a);
// tau_ij = mu (du_i/dx_j + du_j/dx_i) - 2/3 mu div(u) delta_ij, nodal mu
// interpolated to the ip. The div(u) term, scaled by divUScaling, is explicit: rhs
// only.
template <typename Element, typename ShapeFcnView, typename DndxView,
          typename DetJWeightView>
KOKKOS_INLINE_FUNCTION
void momentum_diffusion_fem_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const DetJWeightView& detJWeight,
  const double divUScaling,
  const double* nodalViscosity,
  const double* nodalVelocity,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  // Viscosity, du_i/dx_j and div(u) at the ip.
  double muIp = 0.0;
  double dudx[nDim][nDim] = {};
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    muIp += shapeFcn(ip, ic) * nodalViscosity[ic];
    for (int i = 0; i < nDim; ++i) {
      for (int j = 0; j < nDim; ++j) {
        dudx[i][j] += dndx(ip, ic, j) * nodalVelocity[ic * nDim + i];
      }
    }
  }
  double divU = 0.0;
  for (int j = 0; j < nDim; ++j) {
    divU += dudx[j][j];
  }

  for (int ir = 0; ir < nodesPerElement; ++ir) {

    // mu dw/dx_j, times the volume.
    double muDwdx[nDim];
    for (int j = 0; j < nDim; ++j) {
      muDwdx[j] = muIp * dndx(ip, ir, j) * detJWeight(ip);
    }

    for (int i = 0; i < nDim; ++i) {
      rhs[ir * nDim + i] += 2.0 / 3.0 * divU * divUScaling * muDwdx[i];
      for (int j = 0; j < nDim; ++j) {
        rhs[ir * nDim + i] -= muDwdx[j] * (dudx[i][j] + dudx[j][i]);
      }
    }

    for (int ic = 0; ic < nodesPerElement; ++ic) {

      // mu dw/dx_j du_i/dx_j; column (ic, i).
      double lhsDiag = 0.0;
      for (int j = 0; j < nDim; ++j) {
        lhsDiag += muDwdx[j] * dndx(ip, ic, j);
      }

      // mu dw/dx_j du_j/dx_i; column (ic, j).
      for (int i = 0; i < nDim; ++i) {
        const int row = ir * nDim + i;
        lhs[row * numRows + ic * nDim + i] += lhsDiag;
        for (int j = 0; j < nDim; ++j) {
          lhs[row * numRows + ic * nDim + j] += muDwdx[j] * dndx(ip, ic, i);
        }
      }
    }
  }
}

} // namespace mare

#endif
