/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "continuity/AssembleContinuityFemElemAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/MassFluxIp.h"
#include "simulation/TimeState.h"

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
void assemble_continuity_fem_elem(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& velocityData,
  const auto& pressureData,
  const auto& dpdxData,
  const auto& linsys,
  const double tau,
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
      double nodalDensity[nodesPerElement];
      double nodalVelocity[nodesPerElement * nDim];
      double nodalPressure[nodesPerElement];
      double nodalDpdx[nodesPerElement * nDim];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto velocity = velocityData.entity_values(nodes[node]);
        auto dpdx = dpdxData.entity_values(nodes[node]);
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalVelocity[node * nDim + dim] = velocity(c);
          nodalDpdx[node * nDim + dim] = dpdx(c);
        }
        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Derivatives and the quadrature weight times det J.
      Element::grad_op(coordinates, dndx, detJWeight);

      // Matrix and residual at the current solution.
      constexpr int numRows = nodesPerElement;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < Element::numIp; ++ip) {

        double massFlux[nDim];
        mass_flux_ip<Element>(
          ip, shapeFcn, dndx, tau, nodalDensity, nodalVelocity, nodalPressure,
          nodalDpdx, massFlux);

        for (int ir = 0; ir < nodesPerElement; ++ir) {
          for (int j = 0; j < nDim; ++j) {
            const double dwdx = dndx(ip, ir, j) * detJWeight(ip);
            rhs[ir] += dwdx * massFlux[j] / tau;
            for (int ic = 0; ic < nodesPerElement; ++ic) {
              lhs[ir * numRows + ic] += dwdx * dndx(ip, ic, j);
            }
          }
        }
      }

      // Add the contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleContinuityFemElemAlg::
AssembleContinuityFemElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& pressure,
  stk::mesh::Field<double>& dpdx,
  const TimeState& timeState)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    velocity_(velocity),
    pressure_(pressure),
    dpdx_(dpdx),
    timeState_(timeState)
{
  // nothing to do
}

void
AssembleContinuityFemElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleContinuityFemElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleContinuityFemElemAlg::execute_element(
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

  auto densityData =
    density_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto velocityData =
    velocity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto pressureData =
    pressure_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dpdxData =
    dpdx_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  const double tau = timeState_.timeStep;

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

      assemble_continuity_fem_elem<Element>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        velocityData,
        pressureData,
        dpdxData,
        linsysHandle,
        tau,
        bucketId);
    });
}

} // namespace mare
