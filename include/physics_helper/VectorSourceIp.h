/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef VECTOR_SOURCE_IP_H
#define VECTOR_SOURCE_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// A vector source S_i given at one SCV ip, added to the element rhs (node n,
// component i at n spatialDim + i) of each volume the ip serves:
// rhs[n, i] += S_i V_s (no lhs).
template <typename Element, typename ScvVolumeView>
KOKKOS_INLINE_FUNCTION
void vector_source_ip(
  const int ip,
  const ScvVolumeView& scvVolume,
  const double* sourceIp,
  double* rhs)
{
  constexpr int nDim = Element::spatialDim;

  for (int s = 0; s < Element::numIpVolumes; ++s) {
    const int node = Element::ip_node(ip, s);
    for (int i = 0; i < nDim; ++i) {
      rhs[node * nDim + i] += sourceIp[i] * scvVolume(ip, s);
    }
  }
}

} // namespace mare

#endif
