/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MASS_FLUX_IP_H
#define MASS_FLUX_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Mass flux rho u_j - tau (dp/dx_j - G_j p) at one SCS ip, from nodal rho, u,
// p and the projected pressure gradient G p; dotted with an interface's area
// vector it is the mass flow through the interface.
template <typename Element, typename ShapeFcnView, typename DndxView>
KOKKOS_INLINE_FUNCTION
void mass_flux_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const double tau,
  const double* nodalDensity,
  const double* nodalVelocity,
  const double* nodalPressure,
  const double* nodalGjp,
  double* massFlux)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;

  for (int j = 0; j < nDim; ++j) {
    massFlux[j] = 0.0;
  }

  for (int ic = 0; ic < nodesPerElement; ++ic) {
    const double r = shapeFcn(ip, ic);
    const double rho = nodalDensity[ic];
    const double p = nodalPressure[ic];
    for (int j = 0; j < nDim; ++j) {
      massFlux[j] += r * rho * nodalVelocity[ic * nDim + j]
        - tau * (dndx(ip, ic, j) * p - r * nodalGjp[ic * nDim + j]);
    }
  }
}

} // namespace mare

#endif
