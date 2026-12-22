/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef HEAT_COND_TIME_IP_H
#define HEAT_COND_TIME_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// rho cp dT/dt (backward Euler) at one SCV ip, added to the element lhs and
// rhs of each volume the ip serves; the shape-function table decides lumped
// (shifted) or consistent.
template <typename Element, typename ShapeFcnView, typename ScvVolumeView>
KOKKOS_INLINE_FUNCTION
void heat_cond_time_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const ScvVolumeView& scvVolume,
  const double* nodalDensity,
  const double* nodalSpecificHeat,
  const double* nodalTemperatureNp1,
  const double* nodalTemperatureN,
  const double dt,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;

  double rhoIp = 0.0;
  double cpIp = 0.0;
  double tNp1Ip = 0.0;
  double tNIp = 0.0;
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    rhoIp += r * nodalDensity[ic];
    cpIp += r * nodalSpecificHeat[ic];
    tNp1Ip += r * nodalTemperatureNp1[ic];
    tNIp += r * nodalTemperatureN[ic];
  }

  for (int s = 0; s < Element::numIpVolumes; ++s) {

    // Node that owns this volume.
    const int nn = Element::ip_node(ip, s);

    const double massFac = rhoIp * cpIp * scvVolume(ip, s) / dt;

    for (int ic = 0; ic < nodesPerElement; ++ic) {
      lhs[nn * nodesPerElement + ic] += massFac * shapeFcn(ip, ic);
    }

    rhs[nn] -= massFac * (tNp1Ip - tNIp);
  }
}

} // namespace mare

#endif
