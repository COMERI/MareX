/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef GATHER_H
#define GATHER_H

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/Entity.hpp>
#include <stk_mesh/base/Types.hpp>

namespace mare{

// One entry of the gather list: a field's data and the element array it fills,
// component c of node n at n numComp + c.
template <typename Data, int size>
struct GatherField
{
  const Data& data;
  double (&nodal)[size];

  template <int numNodes>
  KOKKOS_INLINE_FUNCTION
  void copy(const stk::mesh::Entity node, const int n) const
  {
    constexpr int numComp = size / numNodes;
    auto values = data.entity_values(node);
    for (int c = 0; c < numComp; ++c) {
      nodal[n * numComp + c] = values(stk::mesh::ComponentIdx(c));
    }
  }
};

// The list's entry for the coordinates, into the view (node, dim) that the
// element calls read.
template <typename Data, typename CoordinatesView>
struct GatherCoordinates
{
  const Data& data;
  const CoordinatesView& coordinates;

  template <int numNodes>
  KOKKOS_INLINE_FUNCTION
  void copy(const stk::mesh::Entity node, const int n) const
  {
    auto values = data.entity_values(node);
    for (int dim = 0; dim < coordinates.extent_int(1); ++dim) {
      coordinates(n, dim) = values(stk::mesh::ComponentIdx(dim));
    }
  }
};

// Gathers every field of the list in one loop over the element's nodes.
template <int numNodes, typename... Fields>
KOKKOS_INLINE_FUNCTION
void gather(const auto& nodes, const Fields&... fields)
{
  for (int n = 0; n < numNodes; ++n) {
    (fields.template copy<numNodes>(nodes[n], n), ...);
  }
}

} // namespace mare

#endif
