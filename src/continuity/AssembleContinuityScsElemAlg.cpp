/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "continuity/AssembleContinuityScsElemAlg.h"
#include "physics_helper/MassFluxIp.h"

#include "linear_system/LinearSystem.h"
#include "simulation/TimeState.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>

namespace mare{
namespace{

using ExecSpace = stk::ngp::ExecSpace;
using DeviceSpace = stk::ngp::DeviceSpace;

using TeamPolicy = stk::ngp::TeamPolicy<ExecSpace>;
using TeamHandle = typename TeamPolicy::member_type;

template <typename Element>
KOKKOS_FUNCTION
void assemble_element_continuity(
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

  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    Element::area_vec_scratch_size();

  const std::size_t dndxBytes =
    Element::dndx_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        dndxBytes +
        shapeFcnBytes));

  typename Element::CoordinatesView coordinates(
    ptr,
    nodesPerElement,
    nDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::AreaVecView areaVec(
    ptr,
    Element::numScsIp,
    Element::numIpInterfaces,
    nDim);

  ptr += areaVecBytes / sizeof(double);

  typename Element::DndxView dndx(
    ptr,
    Element::numScsIp,
    nodesPerElement,
    nDim);

  ptr += dndxBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScsIp,
    nodesPerElement);

  // The shape functions at the SCS integration points do not depend on the
  // element, so they are filled once per thread.
  Element::shape_fcn(shapeFcn);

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

      // Gather element coordinates, density, velocity, pressure and G p.
      double nodalDensity[nodesPerElement];
      double nodalVelocity[nodesPerElement * nDim];
      double nodalPressure[nodesPerElement];
      double nodalGjp[nodesPerElement * nDim];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord = coordinatesData.entity_values(nodes[node]);
        auto velocity = velocityData.entity_values(nodes[node]);
        auto gjp = dpdxData.entity_values(nodes[node]);

        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalVelocity[node * nDim + dim] = velocity(c);
          nodalGjp[node * nDim + dim] = gjp(c);
        }

        nodalDensity[node] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));

        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute element geometry.
      Element::determinant(coordinates,
                           areaVec);

      Element::grad_op(coordinates,
                       dndx);

      // Element matrix and residual at the current pressure.
      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < Element::numScsIp; ++ip) {

        double massFlux[nDim];
        mass_flux_ip<Element>(
          ip, shapeFcn, dndx, tau, nodalDensity, nodalVelocity, nodalPressure,
          nodalGjp, massFlux);

        for (int s = 0; s < Element::numIpInterfaces; ++s) {

          const int il = Element::lrscv(ip, s, 0);
          const int ir = Element::lrscv(ip, s, 1);

          // -dN/dx_j A_j; il then ir
          double mdot = 0.0;
          for (int j = 0; j < nDim; ++j) {
            mdot += massFlux[j] * areaVec(ip, s, j);
          }

          for (int ic = 0; ic < nodesPerElement; ++ic) {
            double lhsfac = 0.0;
            for (int j = 0; j < nDim; ++j) {
              lhsfac -= dndx(ip, ic, j) * areaVec(ip, s, j);
            }
            lhs[il * nodesPerElement + ic] += lhsfac;
            lhs[ir * nodesPerElement + ic] -= lhsfac;
          }

          // residual; il then ir
          rhs[il] -= mdot / tau;
          rhs[ir] += mdot / tau;
        }
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleContinuityScsElemAlg::
AssembleContinuityScsElemAlg(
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
AssembleContinuityScsElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleContinuityScsElemAlg::execute()
{
  dispatch_element();
}


template <typename Traits>
void
AssembleContinuityScsElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Scs;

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

  // Get the element bucket IDs selected by this topology.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::ELEM_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::area_vec_scratch_size()
    + Element::dndx_scratch_size()
    + Element::shape_fcn_scratch_size();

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

      assemble_element_continuity<Element>(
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
