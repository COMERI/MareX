/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "source/AssembleSteadyThermal3dSrcScvElemAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/ScalarSourceIp.h"
#include "user_function/SteadyThermal3dFunction.h"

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
void assemble_element_source(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& linsys,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int spatialDim = Element::spatialDim;

  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t scvVolumeBytes =
    Element::scv_volume_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        scvVolumeBytes +
        shapeFcnBytes));

  typename Element::CoordinatesView coordinates(
    ptr,
    nodesPerElement,
    spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::ScvVolumeView scvVolume(
    ptr,
    Element::numScvIp,
    Element::numIpVolumes);

  ptr += scvVolumeBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScvIp,
    nodesPerElement);

  // The shape functions at the SCV integration points do not depend on the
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

      // Gather element coordinates.
      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        for (int dim = 0; dim < spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
        }
      }

      // Compute the SCV volumes.
      Element::determinant(coordinates,
                           scvVolume);

      // Element residual; the source adds no lhs.
      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < Element::numScvIp; ++ip) {

        // Coordinates of the ip.
        double xIp[spatialDim] = {};
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          for (int dim = 0; dim < spatialDim; ++dim) {
            xIp[dim] += shapeFcn(ip, ic) * coordinates(ic, dim);
          }
        }

        // Steady source: the time argument is unused.
        double sourceIp = 0.0;
        SteadyThermal3dSource::evaluate(xIp, 0.0, &sourceIp);

        scalar_source_ip<Element>(ip, scvVolume, sourceIp, rhs);
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleSteadyThermal3dSrcScvElemAlg::
AssembleSteadyThermal3dSrcScvElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates)
{
  // nothing to do
}

void
AssembleSteadyThermal3dSrcScvElemAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleSteadyThermal3dSrcScvElemAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleSteadyThermal3dSrcScvElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Scv;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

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
    + Element::scv_volume_scratch_size()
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

      assemble_element_source<Element>(
        team,
        ngpMesh,
        coordinatesData,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
