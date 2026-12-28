/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_DIFFUSION_IP_H
#define MOMENTUM_DIFFUSION_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Viscous flux -tau_ij A_j at one SCS ip and its derivatives, added to the
// element lhs and rhs (row node i, component a at i spatialDim + a) of each
// interface the ip serves; tau_ij = mu (du_i/dx_j + du_j/dx_i)
// - 2/3 mu div(u) delta_ij, nodal mu interpolated to the ip. The div(u) term,
// scaled by divUScaling, is explicit: rhs only.
template <
  typename Element,
  typename ShapeFcnView,
  typename DndxView,
  typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void momentum_diffusion_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const AreaVecView& areaVec,
  const double divUScaling,
  const double* nodalViscosity,
  const double* nodalVelocity,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  // Viscosity and div(u) at the ip.
  double muIp = 0.0;
  double divU = 0.0;
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    muIp += shapeFcn(ip, ic) * nodalViscosity[ic];
    for (int j = 0; j < nDim; ++j) {
      divU += dndx(ip, ic, j) * nodalVelocity[ic * nDim + j];
    }
  }

  for (int s = 0; s < Element::numIpInterfaces; ++s) {

    // Left and right nodes for this interface.
    const int il = Element::lrscv(ip, s, 0);
    const int ir = Element::lrscv(ip, s, 1);

    // div(u) stress; rhs only.
    for (int i = 0; i < nDim; ++i) {
      const double divUStress =
        2.0 / 3.0 * muIp * divU * areaVec(ip, s, i) * divUScaling;
      rhs[il * nDim + i] -= divUStress;
      rhs[ir * nDim + i] += divUStress;
    }

    for (int ic = 0; ic < nodesPerElement; ++ic) {
      for (int i = 0; i < nDim; ++i) {

        const int rowL = il * nDim + i;
        const int rowR = ir * nDim + i;

        double lhsDiag = 0.0;
        for (int j = 0; j < nDim; ++j) {

          const double axj = areaVec(ip, s, j);

          // -mu du_i/dx_j A_j; accumulated for column (ic, i).
          lhsDiag += -muIp * dndx(ip, ic, j) * axj;

          // -mu du_j/dx_i A_j; column (ic, j).
          const double lhsfacT = -muIp * dndx(ip, ic, i) * axj;
          const double uj = nodalVelocity[ic * nDim + j];

          // lhs and rhs; il then ir
          lhs[rowL * numRows + ic * nDim + j] += lhsfacT;
          lhs[rowR * numRows + ic * nDim + j] -= lhsfacT;
          rhs[rowL] -= lhsfacT * uj;
          rhs[rowR] += lhsfacT * uj;
        }

        // -mu du_i/dx_j A_j; lhs and rhs; il then ir
        const double ui = nodalVelocity[ic * nDim + i];
        lhs[rowL * numRows + ic * nDim + i] += lhsDiag;
        lhs[rowR * numRows + ic * nDim + i] -= lhsDiag;
        rhs[rowL] -= lhsDiag * ui;
        rhs[rowR] += lhsDiag * ui;
      }
    }
  }
}

} // namespace mare

#endif
