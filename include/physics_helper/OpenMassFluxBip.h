/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef OPEN_MASS_FLUX_BIP_H
#define OPEN_MASS_FLUX_BIP_H

#include "physics_helper/OpenPressureBip.h"

#include <Kokkos_Core.hpp>

namespace mare{

// lambda = penaltyFactor / L of the weak open pressure, with
// 1/L = sum_faceNodes dN/dx_j n_j.
template <typename FaceElement, typename Element, typename DndxView>
KOKKOS_INLINE_FUNCTION
double open_penalty_bip(
  const int ip,
  const int faceOrdinal,
  const DndxView& dndx,
  const double* normal,
  const double penaltyFactor)
{
  double inverseLength = 0.0;
  for (int faceNode = 0; faceNode < FaceElement::nodesPerElement; ++faceNode) {
    const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
    for (int j = 0; j < Element::spatialDim; ++j) {
      inverseLength += dndx(ip, node, j) * normal[j];
    }
  }
  return penaltyFactor * inverseLength;
}

// Mass flux at an open-boundary ip,
//   rho u_j - tau (dp/dx_j - G_j p) + tau lambda (p - p_open) n_j,
// with p_open from open_pressure_bip and n the outward unit normal; dotted with
// an interface's area vector it is the mass flow through the interface. Nodal
// rho, u, G p, p_bc and the total pressure factor are the face's, in side
// order; nodal p and dndx are the element's.
template <typename FaceElement, typename Element,
          typename ShapeFcnView, typename DndxView, typename AreaVecView>
KOKKOS_INLINE_FUNCTION
void open_mass_flux_bip(
  const int ip,
  const int faceOrdinal,
  const ShapeFcnView& shapeFcn,
  const DndxView& dndx,
  const AreaVecView& areaVec,
  const double tau,
  const double penaltyFactor,
  const double* faceDensity,
  const double* faceVelocity,
  const double* faceGjp,
  const double* nodalPressure,
  const double* facePressureBc,
  const double* faceTotalPressureFactor,
  double* massFlux)
{
  constexpr int nDim = Element::spatialDim;

  double rho = 0.0;
  double p = 0.0;
  double pBc = 0.0;
  double totalPressureFactor = 0.0;
  double u[nDim] = {};
  double rhoU[nDim] = {};
  double gjp[nDim] = {};
  double dpdx[nDim] = {};
  for (int faceNode = 0; faceNode < FaceElement::nodesPerElement; ++faceNode) {
    const double r = shapeFcn(ip, faceNode);
    rho += r * faceDensity[faceNode];
    p += r * nodalPressure[Element::side_node_ordinal(faceOrdinal, faceNode)];
    pBc += r * facePressureBc[faceNode];
    totalPressureFactor += r * faceTotalPressureFactor[faceNode];
    for (int j = 0; j < nDim; ++j) {
      const double uNode = faceVelocity[faceNode * nDim + j];
      u[j] += r * uNode;
      rhoU[j] += r * faceDensity[faceNode] * uNode;
      gjp[j] += r * faceGjp[faceNode * nDim + j];
    }
  }
  for (int node = 0; node < Element::nodesPerElement; ++node) {
    for (int j = 0; j < nDim; ++j) {
      dpdx[j] += dndx(ip, node, j) * nodalPressure[node];
    }
  }

  // Outward unit normal, shared by the interfaces of the ip.
  double aMag = 0.0;
  for (int j = 0; j < nDim; ++j) {
    aMag += areaVec(ip, 0, j) * areaVec(ip, 0, j);
  }
  aMag = Kokkos::sqrt(aMag) * FaceElement::area_sign(ip, 0);
  double normal[nDim];
  for (int j = 0; j < nDim; ++j) {
    normal[j] = areaVec(ip, 0, j) / aMag;
  }

  const double pOpen =
    open_pressure_bip<nDim>(pBc, totalPressureFactor, rho, u, normal);
  const double lambda = open_penalty_bip<FaceElement, Element>(
    ip, faceOrdinal, dndx, normal, penaltyFactor);

  for (int j = 0; j < nDim; ++j) {
    massFlux[j] = rhoU[j] - tau * (dpdx[j] - gjp[j])
      + tau * lambda * (p - pOpen) * normal[j];
  }
}

} // namespace mare

#endif
