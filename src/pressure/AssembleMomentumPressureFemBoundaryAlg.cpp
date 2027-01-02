/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "pressure/AssembleMomentumPressureFemBoundaryAlg.h"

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

template <typename FaceElement>
KOKKOS_FUNCTION
void assemble_momentum_pressure_fem_boundary(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& pressureData,
  const auto& linsys,
  const unsigned bucketId)
{
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int nDim = FaceElement::spatialDim;

  // Number of faces in this bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Per-thread scratch, reused for every face this thread processes.
  typename FaceElement::CoordinatesView faceCoordinates(team.thread_scratch(0));
  typename FaceElement::AreaVecView areaVec(team.thread_scratch(0));
  typename FaceElement::ShapeFcnView shapeFcn(team.thread_scratch(0));

  // The shape functions at the integration points do not depend on the
  // face, so they are filled once per thread.
  FaceElement::shape_fcn(shapeFcn);

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numFaces),
    [&](const stk::mesh::EntityIdx face)
    {
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::FACE_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(face));

      // Gather the face's nodal values.
      double facePressure[nodesPerFace];

      for (int node = 0; node < nodesPerFace; ++node) {
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          faceCoordinates(node, dim) = coord(c);
        }
        facePressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      FaceElement::determinant(faceCoordinates, areaVec);

      // Residual; explicit, so there is no lhs.
      constexpr int numRows = nodesPerFace * nDim;
      double rhs[numRows] = {};

      for (int ip = 0; ip < FaceElement::numIp; ++ip) {

        double p = 0.0;
        for (int ic = 0; ic < nodesPerFace; ++ic) {
          p += shapeFcn(ip, ic) * facePressure[ic];
        }

        for (int ir = 0; ir < nodesPerFace; ++ir) {
          for (int i = 0; i < nDim; ++i) {
            rhs[ir * nDim + i] -= shapeFcn(ip, ir) * p * areaVec(ip, i);
          }
        }
      }

      // Right-hand side only, no matrix entries.
      linsys.template sum_into_rhs<nodesPerFace, nDim>(nodes, rhs);
    });
}

} // namespace

AssembleMomentumPressureFemBoundaryAlg::
AssembleMomentumPressureFemBoundaryAlg(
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
AssembleMomentumPressureFemBoundaryAlg::initialize_connectivity()
{
  linsys_.build_face_to_node_graph(partVec_);
}

void
AssembleMomentumPressureFemBoundaryAlg::execute()
{
  dispatch_face();
}

template <typename Traits>
void
AssembleMomentumPressureFemBoundaryAlg::execute_face(
  const stk::mesh::Selector& selector)
{
  using FaceElement = typename Traits::Fem;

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
      stk::topology::FACE_RANK,
      selector);

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    FaceElement::coordinates_scratch_size()
    + FaceElement::area_vec_scratch_size()
    + FaceElement::shape_fcn_scratch_size();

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

      assemble_momentum_pressure_fem_boundary<FaceElement>(
        team,
        ngpMesh,
        coordinatesData,
        pressureData,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
