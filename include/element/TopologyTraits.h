/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TOPOLOGY_TRAITS_H
#define TOPOLOGY_TRAITS_H

#include "element/CVFEMElementTraits.h"
#include "element/Tet10FEMElement.h"
#include "element/Tri6FEMElement.h"

#include <stk_topology/topology.hpp>

#include <stdexcept>
#include <string>

// The element classes of each supported topology, and the lists of supported
// element topologies, face topologies and face:element pairs (the only place
// they are listed). An algorithm templated on traits picks the class it needs
// (Scs or Scv, or Fem for the Galerkin algorithms); algorithm/TopologyDispatch.h
// expands the lists.

namespace mare{

struct Tet4Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TET_4;
  using Scs = cvfem::Tet4SCSElement;
  using Scv = cvfem::Tet4SCVElement;
};

struct Tet10Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TET_10;
  using Scs = cvfem::Tet10SCSElement;
  using Scv = cvfem::Tet10SCVElement;
  using Fem = fem::Tet10FEMElement;
};

struct Tri3Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TRI_3;
  using Scs = cvfem::Tri3SCSElement;
};

struct Tri6Traits
{
  static constexpr stk::topology::topology_t topo = stk::topology::TRI_6;
  using Scs = cvfem::Tri6SCSElement;
  using Fem = fem::Tri6FEMElement;
};

// A face:element pair of traits.
template <typename FaceTraits, typename ElemTraits>
struct FaceElementPair
{
  using Face = FaceTraits;
  using Elem = ElemTraits;
};

// A list of traits (or of face:element pairs).
template <typename... Entries>
struct TopologyList {};

using SupportedElements = TopologyList<Tet4Traits, Tet10Traits>;

using SupportedFaces = TopologyList<Tri3Traits, Tri6Traits>;

using SupportedFaceElements =
  TopologyList<
    FaceElementPair<Tri3Traits, Tet4Traits>,
    FaceElementPair<Tri6Traits, Tet10Traits>>;

// The lists an algorithm is dispatched over: control-volume algorithms and Galerkin
// FEM algorithms.
struct CvfemTopologies
{
  using Elements = SupportedElements;
  using Faces = SupportedFaces;
  using FaceElements = SupportedFaceElements;
};

struct FemTopologies
{
  using Elements = TopologyList<Tet10Traits>;
  using Faces = TopologyList<Tri6Traits>;
  using FaceElements = TopologyList<FaceElementPair<Tri6Traits, Tet10Traits>>;
};

template <typename... Traits>
int num_face_integration_points(
  const stk::topology topo,
  TopologyList<Traits...>)
{
  const stk::topology::topology_t topos[] = {Traits::topo...};
  const int numIps[] = {Traits::Scs::numScsIp...};
  for (unsigned k = 0; k < sizeof...(Traits); ++k) {
    if (topo == topos[k]) {
      return numIps[k];
    }
  }
  throw std::runtime_error(
    "num_face_integration_points: unsupported face topology " + topo.name());
}

// Host: integration points of a supported face topology; throws otherwise.
inline int num_face_integration_points(const stk::topology topo)
{
  return num_face_integration_points(topo, SupportedFaces{});
}

} // namespace mare

#endif
