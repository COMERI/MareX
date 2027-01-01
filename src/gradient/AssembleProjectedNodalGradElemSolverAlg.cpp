/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "gradient/AssembleProjectedNodalGradElemSolverAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/MomentumPressureIp.h"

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

template <typename ScsElement, typename ScvElement>
KOKKOS_FUNCTION
void assemble_element_projected_nodal_grad(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& scalarQData,
  const auto& dqdxData,
  const auto& linsys,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = ScsElement::nodesPerElement;
  constexpr int nDim = ScsElement::spatialDim;

  // Number of elements in this element-rank bucket.
  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  // Per-thread scratch, reused for every element this thread processes.
  const std::size_t coordinatesBytes = ScsElement::coordinates_scratch_size();
  const std::size_t areaVecBytes = ScsElement::area_vec_scratch_size();
  const std::size_t scsShapeFcnBytes = ScsElement::shape_fcn_scratch_size();
  const std::size_t scvVolumeBytes = ScvElement::scv_volume_scratch_size();
  const std::size_t scvShapeFcnBytes = ScvElement::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        scsShapeFcnBytes +
        scvVolumeBytes +
        scvShapeFcnBytes));

  typename ScsElement::CoordinatesView coordinates(
    ptr, nodesPerElement, nDim);
  ptr += coordinatesBytes / sizeof(double);

  typename ScsElement::AreaVecView areaVec(
    ptr, ScsElement::numScsIp, ScsElement::numIpInterfaces, nDim);
  ptr += areaVecBytes / sizeof(double);

  typename ScsElement::ShapeFcnView scsShapeFcn(
    ptr, ScsElement::numScsIp, nodesPerElement);
  ptr += scsShapeFcnBytes / sizeof(double);

  typename ScvElement::ScvVolumeView scvVolume(
    ptr, ScvElement::numScvIp, ScvElement::numIpVolumes);
  ptr += scvVolumeBytes / sizeof(double);

  typename ScvElement::ShapeFcnView scvShapeFcn(
    ptr, ScvElement::numScvIp, nodesPerElement);

  // The shape functions at the integration points do not depend on the
  // element, so they are filled once per thread.
  ScsElement::shape_fcn(scsShapeFcn);
  ScvElement::shape_fcn(scvShapeFcn);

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

      // Gather element coordinates, the scalar and its nodal gradient.
      double nodalQ[nodesPerElement];
      double nodalDqdx[nodesPerElement][nDim];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord = coordinatesData.entity_values(nodes[node]);
        auto dqdx = dqdxData.entity_values(nodes[node]);

        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalDqdx[node][dim] = dqdx(c);
        }

        nodalQ[node] =
          scalarQData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Compute the SCS area vectors and the SCV volumes.
      ScsElement::determinant(coordinates, areaVec);
      ScvElement::determinant(coordinates, scvVolume);

      // Element matrix and residual at the current gradient, nDim rows per
      // node.
      constexpr int numRows = nodesPerElement * nDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      // Surface term, Int_S q n_j dS: no dependence on the gradient, rhs only.
      for (int ip = 0; ip < ScsElement::numScsIp; ++ip) {
        momentum_pressure_ip<ScsElement>(ip, scsShapeFcn, areaVec, nodalQ, rhs);
      }

      // Mass term, -Int_V G_j q dV: lhs and rhs.
      for (int ip = 0; ip < ScvElement::numScvIp; ++ip) {

        // Gradient at the ip.
        double dqdxIp[nDim] = {};
        for (int ic = 0; ic < nodesPerElement; ++ic) {
          for (int j = 0; j < nDim; ++j) {
            dqdxIp[j] += scvShapeFcn(ip, ic) * nodalDqdx[ic][j];
          }
        }

        for (int s = 0; s < ScvElement::numIpVolumes; ++s) {

          // Node that owns this volume.
          const int nn = ScvElement::ip_node(ip, s);

          const double volume = scvVolume(ip, s);

          for (int j = 0; j < nDim; ++j) {
            const int row = nn * nDim + j;
            for (int ic = 0; ic < nodesPerElement; ++ic) {
              lhs[row * numRows + ic * nDim + j] -= volume * scvShapeFcn(ip, ic);
            }
            rhs[row] += volume * dqdxIp[j];
          }
        }
      }

      // Add the element contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleProjectedNodalGradElemSolverAlg::
AssembleProjectedNodalGradElemSolverAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& scalarQ,
  stk::mesh::Field<double>& dqdx)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    scalarQ_(scalarQ),
    dqdx_(dqdx)
{
  // nothing to do
}

void
AssembleProjectedNodalGradElemSolverAlg::initialize_connectivity()
{
  linsys_.build_elem_to_node_graph(partVec_);
}

void
AssembleProjectedNodalGradElemSolverAlg::execute()
{
  dispatch_element();
}

template <typename Traits>
void
AssembleProjectedNodalGradElemSolverAlg::execute_element(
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

  auto scalarQData =
    scalarQ_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dqdxData =
    dqdx_.data<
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
    ScsElement::coordinates_scratch_size()
    + ScsElement::area_vec_scratch_size()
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

      assemble_element_projected_nodal_grad<ScsElement, ScvElement>(
        team,
        ngpMesh,
        coordinatesData,
        scalarQData,
        dqdxData,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
