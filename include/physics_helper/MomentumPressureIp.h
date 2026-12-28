/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_PRESSURE_IP_H
#define MOMENTUM_PRESSURE_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Pressure flux p A_i at one SCS ip, added to the element rhs (row node i,
// component a at i spatialDim + a) of each interface the ip serves; explicit,
// so there is no lhs.
template <typename Element, typename ShapeFcnView, typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void momentum_pressure_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const AreaVecView& areaVec,
  const double* nodalPressure,
  double* rhs)
{
  constexpr int nDim = Element::spatialDim;

  // Pressure at the ip.
  double pIp = 0.0;
  for (int ic = 0; ic < Element::nodesPerElement; ++ic) {
    pIp += shapeFcn(ip, ic) * nodalPressure[ic];
  }

  for (int s = 0; s < Element::numIpInterfaces; ++s) {

    const int il = Element::lrscv(ip, s, 0);
    const int ir = Element::lrscv(ip, s, 1);

    // flux; il then ir
    for (int i = 0; i < nDim; ++i) {
      const double flux = pIp * areaVec(ip, s, i);
      rhs[il * nDim + i] -= flux;
      rhs[ir * nDim + i] += flux;
    }
  }
}

} // namespace mare

#endif
