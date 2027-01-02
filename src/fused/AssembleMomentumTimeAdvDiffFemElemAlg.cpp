/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "fused/AssembleMomentumTimeAdvDiffFemElemAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/MassFluxIp.h"
#include "physics_helper/MomentumAdvectionFemIp.h"
#include "physics_helper/MomentumDiffusionFemIp.h"
#include "physics_helper/MomentumTimeFemIp.h"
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
void assemble_momentum_time_adv_diff_fem_elem(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& viscosityData,
  const auto& velocityNp1Data,
  const auto& velocityNData,
  const auto& velocityLaggedData,
  const auto& pressureData,
  const auto& dpdxLaggedData,
  const auto& linsys,
  const double tau,
  const double divUScaling,
  const bool lumpedMass,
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
  typename Element::ShapeFcnView timeShapeFcn(team.thread_scratch(0));

  // The shape functions at the integration points do not depend on the
  // element, so they are filled once per thread; the time term's are shifted
  // for a lumped mass.
  Element::shape_fcn(shapeFcn);
  if (lumpedMass) {
    Element::shifted_shape_fcn(timeShapeFcn);
  }
  else {
    Element::shape_fcn(timeShapeFcn);
  }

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
      double nodalViscosity[nodesPerElement];
      double nodalVelocityNp1[nodesPerElement * nDim];
      double nodalVelocityN[nodesPerElement * nDim];
      double nodalVelocityLagged[nodesPerElement * nDim];
      double nodalPressure[nodesPerElement];
      double nodalDpdxLagged[nodesPerElement * nDim];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto velocityNp1 = velocityNp1Data.entity_values(nodes[node]);
        auto velocityN = velocityNData.entity_values(nodes[node]);
        auto velocityLagged = velocityLaggedData.entity_values(nodes[node]);
        auto dpdxLagged = dpdxLaggedData.entity_values(nodes[node]);
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalVelocityNp1[node * nDim + dim] = velocityNp1(c);
          nodalVelocityN[node * nDim + dim] = velocityN(c);
          nodalVelocityLagged[node * nDim + dim] = velocityLagged(c);
          nodalDpdxLagged[node * nDim + dim] = dpdxLagged(c);
        }
        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        nodalViscosity[node] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Derivatives and the quadrature weight times det J.
      Element::grad_op(coordinates, dndx, detJWeight);

      // Matrix and residual at the current solution.
      constexpr int numRows = nodesPerElement * nDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < Element::numIp; ++ip) {

        double massFlux[nDim];
        mass_flux_ip<Element>(
          ip, shapeFcn, dndx, tau, nodalDensity, nodalVelocityLagged,
          nodalPressure, nodalDpdxLagged, massFlux);

        momentum_advection_fem_ip<Element>(
          ip, shapeFcn, dndx, detJWeight, massFlux, nodalVelocityNp1, lhs, rhs);

        momentum_diffusion_fem_ip<Element>(
          ip, shapeFcn, dndx, detJWeight, divUScaling, nodalViscosity,
          nodalVelocityNp1, lhs, rhs);

        momentum_time_fem_ip<Element>(
          ip, timeShapeFcn, detJWeight, nodalDensity, nodalVelocityNp1,
          nodalVelocityN, tau, lhs, rhs);
      }

      // Add the contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleMomentumTimeAdvDiffFemElemAlg::
AssembleMomentumTimeAdvDiffFemElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& viscosity,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& velocityLagged,
  stk::mesh::Field<double>& pressure,
  stk::mesh::Field<double>& dpdxLagged,
  const TimeState& timeState,
  const double divUScaling,
  const bool lumpedMass)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    viscosity_(viscosity),
    velocityNp1_(velocity.field_of_state(stk::mesh::StateNP1)),
    velocityN_(velocity.field_of_state(stk::mesh::StateN)),
    velocityLagged_(velocityLagged),
    pressure_(pressure),
    dpdxLagged_(dpdxLagged),
    timeState_(timeState),
    divUScaling_(divUScaling),
    lumpedMass_(lumpedMass)
{
  // nothing to do
}

void
AssembleMomentumTimeAdvDiffFemElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleMomentumTimeAdvDiffFemElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleMomentumTimeAdvDiffFemElemAlg::execute_element(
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

  auto viscosityData =
    viscosity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto velocityNp1Data =
    velocityNp1_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto velocityNData =
    velocityN_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto velocityLaggedData =
    velocityLagged_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto pressureData =
    pressure_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dpdxLaggedData =
    dpdxLagged_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  const double tau = timeState_.timeStep;
  const double divUScaling = divUScaling_;
  const bool lumpedMass = lumpedMass_;

  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::ELEM_RANK,
      selector);

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::dndx_scratch_size()
    + Element::det_j_weight_scratch_size()
    + 2 * Element::shape_fcn_scratch_size();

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

      assemble_momentum_time_adv_diff_fem_elem<Element>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        viscosityData,
        velocityNp1Data,
        velocityNData,
        velocityLaggedData,
        pressureData,
        dpdxLaggedData,
        linsysHandle,
        tau,
        divUScaling,
        lumpedMass,
        bucketId);
    });
}

} // namespace mare
