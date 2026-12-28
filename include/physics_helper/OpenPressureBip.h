/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef OPEN_PRESSURE_BIP_H
#define OPEN_PRESSURE_BIP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Static pressure at an open-boundary ip from the specified pressure pBc:
// pBc, except where fluid is entrained (u_j A_j < 0) and pBc is a total
// pressure (totalPressureFactor 1), where it is pBc - 1/2 rho u_n^2, u_n the
// normal component of the ip velocity. Every algorithm that needs the open
// pressure calls this, so they agree on it.
template <int nDim, typename AreaVec>
KOKKOS_INLINE_FUNCTION
double open_pressure_bip(
  const double pBc,
  const double totalPressureFactor,
  const double rho,
  const double* u,
  const AreaVec& area)
{
  double uDotA = 0.0;
  double aSq = 0.0;
  for (int j = 0; j < nDim; ++j) {
    uDotA += u[j] * area[j];
    aSq += area[j] * area[j];
  }
  return uDotA < 0.0
    ? pBc - totalPressureFactor * 0.5 * rho * uDotA * uDotA / aSq
    : pBc;
}

} // namespace mare

#endif
