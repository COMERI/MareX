/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_NSO_IP_H
#define MOMENTUM_NSO_IP_H

#include "element/MetricTensor.h"

#include <Kokkos_Core.hpp>

namespace mare{

// Viscosity nu_k of the nonlinear stabilization operator at one ip, and gUpper:
//   nu_k = min(0.1 sqrt(rho u_i gLower_ij rho u_j),
//              |R_k| / sqrt(du_k/dx_i gUpper_ij du_k/dx_j)),
//   R_k = d(rho u_j u_k)/dx_j - u_k d(rho u_j)/dx_j - rho u_j du_k/dx_j.
// R_k is zero for the exact fields and, from interpolated products, the
// unresolved part of the advection. It needs first derivatives only.
template <typename Element, typename ShapeFcnView, typename DndxView>
KOKKOS_INLINE_FUNCTION
void momentum_nso_viscosity_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const double* nodalDensity,
  const double* nodalVelocity,
  double nu[3],
  double gUpper[3][3])
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;

  // Fraction of the first-order upwind viscosity that bounds nu.
  constexpr double upwindFactor = 0.1;
  constexpr double small = 1.0e-16;

  double gLower[3][3];
  metric_tensor<Element>(ip, dndx, gUpper, gLower);

  // rho u_j, d(rho u_j)/dx_j, u_k, du_k/dx_j and d(rho u_j u_k)/dx_j.
  double rhoU[nDim] = {};
  double divRhoU = 0.0;
  double u[nDim] = {};
  double dudx[nDim][nDim] = {};
  double divRhoUu[nDim] = {};
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    const double* uNode = &nodalVelocity[ic * nDim];
    double rhoUDotDn = 0.0;
    for (int j = 0; j < nDim; ++j) {
      const double rhoUNode = nodalDensity[ic] * uNode[j];
      rhoU[j] += r * rhoUNode;
      rhoUDotDn += rhoUNode * dndx(ip, ic, j);
    }
    divRhoU += rhoUDotDn;
    for (int k = 0; k < nDim; ++k) {
      u[k] += r * uNode[k];
      divRhoUu[k] += rhoUDotDn * uNode[k];
      for (int j = 0; j < nDim; ++j) {
        dudx[k][j] += uNode[k] * dndx(ip, ic, j);
      }
    }
  }

  double upwind = 0.0;
  for (int i = 0; i < nDim; ++i) {
    for (int j = 0; j < nDim; ++j) {
      upwind += rhoU[i] * gLower[i][j] * rhoU[j];
    }
  }
  const double nuUpwind = upwindFactor * Kokkos::sqrt(upwind);

  for (int k = 0; k < nDim; ++k) {
    double residual = divRhoUu[k] - u[k] * divRhoU;
    double gradSquared = 0.0;
    for (int i = 0; i < nDim; ++i) {
      residual -= rhoU[i] * dudx[k][i];
      for (int j = 0; j < nDim; ++j) {
        gradSquared += dudx[k][i] * gUpper[i][j] * dudx[k][j];
      }
    }
    nu[k] = Kokkos::fmin(
      nuUpwind, Kokkos::fabs(residual) / Kokkos::sqrt(gradSquared + small));
  }
}

// Nonlinear stabilization operator of momentum at one SCS ip, added to the
// element lhs and rhs (row node i, component a at i spatialDim + a) of each
// interface the ip serves:
//   F_k = -nu_k gUpper_ij du_k/dx_j A_i,
// with nu_k of momentum_nso_viscosity_ip, held fixed in the lhs.
template <typename Element, typename ShapeFcnView, typename DndxView,
          typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void momentum_nso_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const AreaVecView& areaVec,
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

  for (int s = 0; s < Element::numIpInterfaces; ++s) {

    const int il = Element::lrscv(ip, s, 0);
    const int ir = Element::lrscv(ip, s, 1);

    // gUpper_ij A_i
    double gArea[nDim] = {};
    for (int j = 0; j < nDim; ++j) {
      for (int i = 0; i < nDim; ++i) {
        gArea[j] += gUpper[i][j] * areaVec(ip, s, i);
      }
    }

    for (int ic = 0; ic < nodesPerElement; ++ic) {

      double gAreaDotDn = 0.0;
      for (int j = 0; j < nDim; ++j) {
        gAreaDotDn += gArea[j] * dndx(ip, ic, j);
      }

      for (int k = 0; k < nDim; ++k) {
        const int rowL = il * nDim + k;
        const int rowR = ir * nDim + k;
        const int col = ic * nDim + k;
        const double lhsfac = -nu[k] * gAreaDotDn;
        const double flux = lhsfac * nodalVelocity[col];
        lhs[rowL * numRows + col] += lhsfac;
        lhs[rowR * numRows + col] -= lhsfac;
        rhs[rowL] -= flux;
        rhs[rowR] += flux;
      }
    }
  }
}

} // namespace mare

#endif
