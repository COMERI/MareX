/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_TIME_IP_H
#define MOMENTUM_TIME_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// rho du_i/dt (backward Euler) at one SCV ip, added to the element lhs and
// rhs (row node i, component a at i spatialDim + a) of each volume the ip
// serves; the shape-function table decides lumped (shifted) or consistent.
template <typename Element, typename ShapeFcnView, typename ScvVolumeView>
KOKKOS_INLINE_FUNCTION
void momentum_time_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const ScvVolumeView& scvVolume,
  const double* nodalDensity,
  const double* nodalVelocityNp1,
  const double* nodalVelocityN,
  const double dt,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;
  constexpr int numRows = nodesPerElement * nDim;

  double rhoIp = 0.0;
  double duIp[nDim] = {};
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    rhoIp += r * nodalDensity[ic];
    for (int i = 0; i < nDim; ++i) {
      duIp[i] += r * (nodalVelocityNp1[ic * nDim + i] - nodalVelocityN[ic * nDim + i]);
    }
  }

  for (int s = 0; s < Element::numIpVolumes; ++s) {

    // Node that owns this volume.
    const int nn = Element::ip_node(ip, s);

    const double massFac = rhoIp * scvVolume(ip, s) / dt;

    for (int i = 0; i < nDim; ++i) {
      const int row = nn * nDim + i;
      for (int ic = 0; ic < nodesPerElement; ++ic) {
        lhs[row * numRows + ic * nDim + i] += massFac * shapeFcn(ip, ic);
      }
      rhs[row] -= massFac * duIp[i];
    }
  }
}

} // namespace mare

#endif
