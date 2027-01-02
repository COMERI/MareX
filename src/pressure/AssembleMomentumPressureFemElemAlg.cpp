/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "pressure/AssembleMomentumPressureFemElemAlg.h"

#include "linear_system/LinearSystem.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{
namespace{

using ExecSpace = stk::ngp::ExecSpace;
using DeviceSpace = stk::ngp::DeviceSpace;

using TeamPolicy = stk::ngp::TeamPolicy<ExecSpace>;
using TeamHandle = typename TeamPolicy::member_type;

template <typename Element>
KOKKOS_FUNCTION
void assemble_momentum_pressure_fem_elem(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& pressureData,
  const auto& linsys,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nDim = Element::spatialDim;

  // Number of elements in this bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  typename Element::CoordinatesView coordinates(team.thread_scratch(0));
  typename Element::DndxView dndx(team.thread_scratch(0));
  typename Element::DetJWeightView detJWeight(team.thread_scratch(0));
  typename Element::ShapeFcnView shapeFcn(team.thread_scratch(0));

  // The shape functions at the integration points do not depend on the
  // element, so they are filled once per thread.
  Element::shape_fcn(shapeFcn);

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numElements),
    [&](const stk::mesh::EntityIdx elem)
    {
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::ELEM_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(elem));

      // Gather the element's nodal values.
      double nodalPressure[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
        }
        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Derivatives and the quadrature weight times det J.
      Element::grad_op(coordinates, dndx, detJWeight);

      // Residual; explicit, so there is no lhs.
      constexpr int numRows = nodesPerElement * nDim;
      double rhs[numRows] = {};

      for (int ip = 0; ip < Element::numIp; ++ip) {

        double p = 0.0;
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          p += shapeFcn(ip, ic) * nodalPressure[ic];
        }

        for (int ir = 0; ir < nodesPerElement; ++ir) {
          for (int i = 0; i < nDim; ++i) {
            rhs[ir * nDim + i] += dndx(ip, ir, i) * p * detJWeight(ip);
          }
        }
      }

      // Right-hand side only, no matrix entries.
      linsys.template sum_into_rhs<nodesPerElement, nDim>(nodes, rhs);
    });
}

} // namespace

AssembleMomentumPressureFemElemAlg::
AssembleMomentumPressureFemElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& pressure)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    pressure_(pressure)
{
  // nothing to do
}

void
AssembleMomentumPressureFemElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleMomentumPressureFemElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleMomentumPressureFemElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Fem;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto pressureData =
    pressure_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::ELEM_RANK,
      selector);

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::dndx_scratch_size()
    + Element::det_j_weight_scratch_size()
    + Element::shape_fcn_scratch_size();

  // One team corresponds to one bucket.
  Kokkos::parallel_for(
    TeamPolicy(
      bucketIds.size(),
      Kokkos::AUTO)
      .set_scratch_size(
        0,
        Kokkos::PerThread(scratchBytes)),

    KOKKOS_LAMBDA(
      const TeamHandle& team) {
      const unsigned bucketId =
        bucketIds.get<ExecSpace>(
          team.league_rank());

      assemble_momentum_pressure_fem_elem<Element>(
        team,
        ngpMesh,
        coordinatesData,
        pressureData,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
