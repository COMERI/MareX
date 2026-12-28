/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "fused/AssembleMomentumTimeAdvDiffElemAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/MassFluxIp.h"
#include "physics_helper/MomentumAdvectionIp.h"
#include "physics_helper/MomentumDiffusionIp.h"
#include "physics_helper/MomentumTimeIp.h"
#include "simulation/TimeState.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldState.hpp>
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

template <typename ScsElement, typename ScvElement>
KOKKOS_FUNCTION
void assemble_element_momentum_time_adv_diff(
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
  const double dt,
  const double divUScaling,
  const bool lumpedMass,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = ScsElement::nodesPerElement;
  constexpr int nDim = ScsElement::spatialDim;

  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes; the
  // coordinates are shared by the SCS and SCV geometry.
  const std::size_t coordinatesBytes =
    ScsElement::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    ScsElement::area_vec_scratch_size();

  const std::size_t dndxBytes =
    ScsElement::dndx_scratch_size();

  const std::size_t scsShapeFcnBytes =
    ScsElement::shape_fcn_scratch_size();

  const std::size_t scvVolumeBytes =
    ScvElement::scv_volume_scratch_size();

  const std::size_t scvShapeFcnBytes =
    ScvElement::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        dndxBytes +
        scsShapeFcnBytes +
        scvVolumeBytes +
        scvShapeFcnBytes));

  typename ScsElement::CoordinatesView coordinates(
    ptr,
    nodesPerElement,
    ScsElement::spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename ScsElement::AreaVecView areaVec(
    ptr,
    ScsElement::numScsIp,
    ScsElement::numIpInterfaces,
    ScsElement::spatialDim);

  ptr += areaVecBytes / sizeof(double);

  typename ScsElement::DndxView dndx(
    ptr,
    ScsElement::numScsIp,
    nodesPerElement,
    ScsElement::spatialDim);

  ptr += dndxBytes / sizeof(double);

  typename ScsElement::ShapeFcnView scsShapeFcn(
    ptr,
    ScsElement::numScsIp,
    nodesPerElement);

  ptr += scsShapeFcnBytes / sizeof(double);

  typename ScvElement::ScvVolumeView scvVolume(
    ptr,
    ScvElement::numScvIp,
    ScvElement::numIpVolumes);

  ptr += scvVolumeBytes / sizeof(double);

  typename ScvElement::ShapeFcnView scvShapeFcn(
    ptr,
    ScvElement::numScvIp,
    nodesPerElement);

  // The shape-function tables do not depend on the element, so they are
  // filled once per thread; the SCV table is shifted for a lumped mass.
  ScsElement::shape_fcn(scsShapeFcn);

  if (lumpedMass) {
    ScvElement::shifted_shape_fcn(scvShapeFcn);
  }
  else {
    ScvElement::shape_fcn(scvShapeFcn);
  }

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numElements),
    [&](const stk::mesh::EntityIdx elem)
    {
      // Get the element's connected nodes.
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::ELEM_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(elem));

      // Gather element coordinates, properties, the new, old and lagged
      // velocity, the pressure and the lagged G p once for all terms.
      double nodalDensity[nodesPerElement];
      double nodalViscosity[nodesPerElement];
      double nodalPressure[nodesPerElement];
      double nodalVelocityNp1[nodesPerElement * nDim];
      double nodalVelocityN[nodesPerElement * nDim];
      double nodalVelocityLagged[nodesPerElement * nDim];
      double nodalGjpLagged[nodesPerElement * nDim];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord = coordinatesData.entity_values(nodes[node]);
        auto velocityNp1 = velocityNp1Data.entity_values(nodes[node]);
        auto velocityN = velocityNData.entity_values(nodes[node]);
        auto velocityLagged = velocityLaggedData.entity_values(nodes[node]);
        auto gjp = dpdxLaggedData.entity_values(nodes[node]);

        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalVelocityNp1[node * nDim + dim] = velocityNp1(c);
          nodalVelocityN[node * nDim + dim] = velocityN(c);
          nodalVelocityLagged[node * nDim + dim] = velocityLagged(c);
          nodalGjpLagged[node * nDim + dim] = gjp(c);
        }

        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalViscosity[node] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute the SCS and SCV geometry.
      ScsElement::determinant(coordinates,
                              areaVec);

      ScsElement::grad_op(coordinates,
                          dndx);

      ScvElement::determinant(coordinates,
                              scvVolume);

      // Element matrix and residual at the current velocity, nDim rows per
      // node.
      constexpr int numRows = nodesPerElement * nDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < ScsElement::numScsIp; ++ip) {
        double massFlux[nDim];
        mass_flux_ip<ScsElement>(
          ip, scsShapeFcn, dndx, dt, nodalDensity, nodalVelocityLagged,
          nodalPressure, nodalGjpLagged, massFlux);

        momentum_advection_ip<ScsElement>(
          ip, scsShapeFcn, areaVec, massFlux, nodalVelocityNp1, nodalPressure,
          lhs, rhs);

        momentum_diffusion_ip<ScsElement>(
          ip, scsShapeFcn, dndx, areaVec, divUScaling, nodalViscosity,
          nodalVelocityNp1, lhs, rhs);
      }

      for (int ip = 0; ip < ScvElement::numScvIp; ++ip) {
        momentum_time_ip<ScvElement>(
          ip, scvShapeFcn, scvVolume, nodalDensity, nodalVelocityNp1,
          nodalVelocityN, dt, lhs, rhs);
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleMomentumTimeAdvDiffElemAlg::
AssembleMomentumTimeAdvDiffElemAlg(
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
AssembleMomentumTimeAdvDiffElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleMomentumTimeAdvDiffElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleMomentumTimeAdvDiffElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using ScsElement = typename Traits::Scs;
  using ScvElement = typename Traits::Scv;

  static_assert(ScsElement::nodesPerElement == ScvElement::nodesPerElement);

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

  // Local copy for the device lambda (no capture of this).
  const double dt = timeState_.timeStep;
  const double divUScaling = divUScaling_;
  const bool lumpedMass = lumpedMass_;

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  // Get the element bucket IDs selected by this topology.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::ELEM_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    ScsElement::coordinates_scratch_size()
    + ScsElement::area_vec_scratch_size()
    + ScsElement::dndx_scratch_size()
    + ScsElement::shape_fcn_scratch_size()
    + ScvElement::scv_volume_scratch_size()
    + ScvElement::shape_fcn_scratch_size();

  // One team corresponds to one bucket.
  Kokkos::parallel_for(
    TeamPolicy(
      numBuckets,
      Kokkos::AUTO)
      .set_scratch_size(
        0,
        Kokkos::PerThread(scratchBytes)),

    KOKKOS_LAMBDA(
      const TeamHandle& team) {
      const unsigned bucketId =
        bucketIds.get<ExecSpace>(
          team.league_rank());

      assemble_element_momentum_time_adv_diff<ScsElement, ScvElement>(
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
        dt,
        divUScaling,
        lumpedMass,
        bucketId);
    });
}

} // namespace mare
