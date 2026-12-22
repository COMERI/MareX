/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SCALAR_SOURCE_IP_H
#define SCALAR_SOURCE_IP_H

#include <Kokkos_Core.hpp>

namespace mare{

// A source S given at one SCV ip, added to the element rhs of each volume
// the ip serves: rhs[n] += S V_s (no lhs).
template <typename Element, typename ScvVolumeView>
KOKKOS_INLINE_FUNCTION
void scalar_source_ip(
  const int ip,
  const ScvVolumeView& scvVolume,
  const double sourceIp,
  double* rhs)
{
  for (int s = 0; s < Element::numIpVolumes; ++s) {
    rhs[Element::ip_node(ip, s)] += sourceIp * scvVolume(ip, s);
  }
}

} // namespace mare

#endif
