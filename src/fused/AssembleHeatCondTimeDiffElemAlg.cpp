/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "fused/AssembleHeatCondTimeDiffElemAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/HeatCondTimeIp.h"
#include "physics_helper/ScalarDiffusionIp.h"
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
void assemble_element_time_diff(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& specificHeatData,
  const auto& conductivityData,
  const auto& temperatureNp1Data,
  const auto& temperatureNData,
  const auto& linsys,
  const double dt,
  const bool lumpedMass,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = ScsElement::nodesPerElement;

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

      // Gather element coordinates, properties and the new and old
      // temperature once for both terms.
      double nodalDensity[nodesPerElement];
      double nodalSpecificHeat[nodesPerElement];
      double nodalConductivity[nodesPerElement];
      double nodalTemperatureNp1[nodesPerElement];
      double nodalTemperatureN[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (unsigned dim = 0; dim < ScsElement::spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalSpecificHeat[node] =
          specificHeatData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalConductivity[node] =
          conductivityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalTemperatureNp1[node] =
          temperatureNp1Data.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalTemperatureN[node] =
          temperatureNData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute the SCS and SCV geometry.
      ScsElement::determinant(coordinates,
                              areaVec);

      ScsElement::grad_op(coordinates,
                          dndx);

      ScvElement::determinant(coordinates,
                              scvVolume);

      // Element matrix and residual at the current temperature.
      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < ScsElement::numScsIp; ++ip) {
        scalar_diffusion_ip<ScsElement>(
          ip, scsShapeFcn, dndx, areaVec, nodalConductivity,
          nodalTemperatureNp1, lhs, rhs);
      }

      for (int ip = 0; ip < ScvElement::numScvIp; ++ip) {
        heat_cond_time_ip<ScvElement>(
          ip, scvShapeFcn, scvVolume, nodalDensity, nodalSpecificHeat,
          nodalTemperatureNp1, nodalTemperatureN, dt, lhs, rhs);
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleHeatCondTimeDiffElemAlg::
AssembleHeatCondTimeDiffElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& specificHeat,
  stk::mesh::Field<double>& conductivity,
  stk::mesh::Field<double>& temperature,
  const TimeState& timeState,
  const bool lumpedMass)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    specificHeat_(specificHeat),
    conductivity_(conductivity),
    temperatureNp1_(temperature.field_of_state(stk::mesh::StateNP1)),
    temperatureN_(temperature.field_of_state(stk::mesh::StateN)),
    timeState_(timeState),
    lumpedMass_(lumpedMass)
{
  // nothing to do
}

void
AssembleHeatCondTimeDiffElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleHeatCondTimeDiffElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleHeatCondTimeDiffElemAlg::execute_element(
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

  auto specificHeatData =
    specificHeat_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto conductivityData =
    conductivity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureNp1Data =
    temperatureNp1_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureNData =
    temperatureN_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Local copy for the device lambda (no capture of this).
  const double dt = timeState_.timeStep;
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

      assemble_element_time_diff<ScsElement, ScvElement>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        specificHeatData,
        conductivityData,
        temperatureNp1Data,
        temperatureNData,
        linsysHandle,
        dt,
        lumpedMass,
        bucketId);
    });
}

} // namespace mare
