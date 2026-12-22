/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SCALAR_DIFFUSION_IP_H
#define SCALAR_DIFFUSION_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// Diffusive flux qDiff = -k dq/dx_j A_j at one SCS ip and its derivatives,
// added to the element lhs and rhs of each interface the ip serves; nodal k
// interpolated to the ip.
template <
  typename Element,
  typename ShapeFcnView,
  typename DndxView,
  typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void scalar_diffusion_ip(
  const int ip,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const AreaVecView& areaVec,
  const double* nodalConductivity,
  const double* nodalScalar,
  double* lhs,
  double* rhs)
{
  constexpr int nodesPerElement = Element::nodesPerElement;

  // Conductivity at the ip.
  double kIp = 0.0;
  for (int ic = 0; ic < nodesPerElement; ++ic) {
    kIp += shapeFcn(ip, ic) * nodalConductivity[ic];
  }

  for (int s = 0; s < Element::numIpInterfaces; ++s) {

    // Left and right nodes for this interface.
    const int il = Element::lrscv(ip, s, 0);
    const int ir = Element::lrscv(ip, s, 1);

    double qDiff = 0.0;
    for (int ic = 0; ic < nodesPerElement; ++ic) {
      double lhsfacDiff = 0.0;
      for (int j = 0; j < Element::spatialDim; ++j) {
        lhsfacDiff += -kIp * dndx(ip, ic, j) * areaVec(ip, s, j);
      }
      qDiff += lhsfacDiff * nodalScalar[ic];

      // lhs; il then ir
      lhs[il * nodesPerElement + ic] += lhsfacDiff;
      lhs[ir * nodesPerElement + ic] -= lhsfacDiff;
    }

    // rhs; il then ir
    rhs[il] -= qDiff;
    rhs[ir] += qDiff;
  }
}

} // namespace mare

#endif
