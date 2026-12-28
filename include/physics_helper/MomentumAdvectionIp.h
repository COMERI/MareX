/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_ADVECTION_IP_H
#define MOMENTUM_ADVECTION_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Advection and pressure flux mdot u_i + p A_i at one SCS ip (central u),
// added to the element lhs and rhs (row node i, component a at i spatialDim
// + a) of each interface the ip serves; mdot = massFlux_j A_j is held fixed
// and the pressure is explicit (rhs only).
template <typename Element, typename ShapeFcnView, typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void momentum_advection_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const AreaVecView& areaVec,
  const double* massFlux,
  const double* nodalVelocity,
  const double* nodalPressure,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  // Velocity and pressure at the ip.
  double uIp[nDim] = {};
  double pIp = 0.0;
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    pIp += r * nodalPressure[ic];
    for (int i = 0; i < nDim; ++i) {
      uIp[i] += r * nodalVelocity[ic * nDim + i];
    }
  }

  for (int s = 0; s < Element::numIpInterfaces; ++s) {

    const int il = Element::lrscv(ip, s, 0);
    const int ir = Element::lrscv(ip, s, 1);

    double mdot = 0.0;
    for (int j = 0; j < nDim; ++j) {
      mdot += massFlux[j] * areaVec(ip, s, j);
    }

    for (int i = 0; i < nDim; ++i) {

      const int rowL = il * nDim + i;
      const int rowR = ir * nDim + i;

      // flux; il then ir
      const double flux = mdot * uIp[i] + pIp * areaVec(ip, s, i);
      rhs[rowL] -= flux;
      rhs[rowR] += flux;

      // d(mdot u_i)/du_i; il then ir
      for (int ic = 0; ic < nodesPerElement; ++ic) {
        const double lhsfac = mdot * shapeFcn(ip, ic);
        lhs[rowL * numRows + ic * nDim + i] += lhsfac;
        lhs[rowR * numRows + ic * nDim + i] -= lhsfac;
      }
    }
  }
}

} // namespace mare

#endif
