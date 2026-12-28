/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "diffusion/AssembleMomentumDiffusionScsElemAlg.h"
#include "physics_helper/MomentumDiffusionIp.h"

#include "linear_system/LinearSystem.h"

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
void assemble_element_momentum_diffusion(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& velocityData,
  const auto& viscosityData,
  const auto& linsys,
  const double divUScaling,
  const unsigned bucketId)
{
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
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::AreaVecView areaVec(
    ptr,
    Element::numScsIp,
    Element::numIpInterfaces,
    Element::spatialDim);

  ptr += areaVecBytes / sizeof(double);

  typename Element::DndxView dndx(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += dndxBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement);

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

      constexpr int nodesPerElement = Element::nodesPerElement;
      constexpr int nDim = Element::spatialDim;

      // Gather element coordinates, velocity and viscosity.
      double nodalVelocity[nodesPerElement * nDim];
      double nodalViscosity[nodesPerElement];

      for (int node = 0; node < Element::nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (unsigned dim = 0; dim < Element::spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }

        auto velocity =
          velocityData.entity_values(nodes[node]);

        for (int dim = 0; dim < nDim; ++dim) {
          nodalVelocity[node * nDim + dim] =
            velocity(stk::mesh::ComponentIdx(dim));
        }

        nodalViscosity[node] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute element geometry.
      Element::determinant(coordinates,
                           areaVec);

      Element::grad_op(coordinates,
                       dndx);

      // Element matrix and residual at the current velocity, nDim rows per
      // node.
      constexpr int numRows = nodesPerElement * nDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < Element::numScsIp; ++ip) {
        momentum_diffusion_ip<Element>(
          ip, shapeFcn, dndx, areaVec, divUScaling, nodalViscosity,
          nodalVelocity, lhs, rhs);
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleMomentumDiffusionScsElemAlg::
AssembleMomentumDiffusionScsElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& viscosity,
  const double divUScaling)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    velocity_(velocity),
    viscosity_(viscosity),
    divUScaling_(divUScaling)
{
  // nothing to do
}

void
AssembleMomentumDiffusionScsElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleMomentumDiffusionScsElemAlg::execute()
{
  dispatch_element();
}


template <typename Traits>
void
AssembleMomentumDiffusionScsElemAlg::execute_element(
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

  auto velocityData =
    velocity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto viscosityData =
    viscosity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Local copy for the device lambda (no capture of this).
  const double divUScaling = divUScaling_;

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

      assemble_element_momentum_diffusion<Element>(
        team,
        ngpMesh,
        coordinatesData,
        velocityData,
        viscosityData,
        linsysHandle,
        divUScaling,
        bucketId);
    });
}

} // namespace mare
