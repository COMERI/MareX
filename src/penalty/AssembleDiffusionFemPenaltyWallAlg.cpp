/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "penalty/AssembleDiffusionFemPenaltyWallAlg.h"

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

template <typename FaceElement, typename Element>
KOKKOS_FUNCTION
void assemble_diffusion_fem_penalty_wall(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& temperatureData,
  const auto& temperatureBcData,
  const auto& conductivityData,
  const auto& linsys,
  const double penaltyFactor,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int nDim = FaceElement::spatialDim;

  // Number of faces in this bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Per-thread scratch, reused for every face this thread processes.
  typename Element::CoordinatesView coordinates(team.thread_scratch(0));
  typename Element::template FaceDndxView<FaceElement> dndx(team.thread_scratch(0));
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
      const stk::mesh::FastMeshIndex faceIndex{
        bucketId,
        static_cast<unsigned>(face)};

      // The boundary face's element and the face's ordinal in it.
      const stk::mesh::Entity elem =
        ngpMesh.get_elements(stk::topology::FACE_RANK, faceIndex)[0];

      const int faceOrdinal =
        ngpMesh.get_element_ordinals(stk::topology::FACE_RANK, faceIndex)[0];

      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh.get_nodes(
          stk::topology::ELEM_RANK,
          ngpMesh.fast_mesh_index(elem));

      // Gather the element's nodal values.
      double nodalTemperature[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
        }
        nodalTemperature[node] =
          temperatureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Gather the face's, in side order so the area vector points outward.
      double faceTemperatureBc[nodesPerFace];
      double faceConductivity[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        for (int dim = 0; dim < nDim; ++dim) {
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
        }
        faceTemperatureBc[faceNode] =
          temperatureBcData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        faceConductivity[faceNode] =
          conductivityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Area vectors, and the element's derivatives at the face points.
      FaceElement::determinant(faceCoordinates, areaVec);

      Element::template face_grad_op<FaceElement>(
        faceOrdinal, coordinates, dndx);

      // Matrix and residual at the current solution.
      constexpr int numRows = nodesPerElement;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < FaceElement::numIp; ++ip) {

        // Outward unit normal and the area at the point.
        double aMag = 0.0;
        for (int j = 0; j < nDim; ++j) {
          aMag += areaVec(ip, j) * areaVec(ip, j);
        }
        aMag = Kokkos::sqrt(aMag);
        double normal[nDim];
        for (int j = 0; j < nDim; ++j) {
          normal[j] = areaVec(ip, j) / aMag;
        }

        double conductivity = 0.0;
        double temperature = 0.0;
        double temperatureBc = 0.0;
        double inverseLength = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          const double r = shapeFcn(ip, faceNode);
          conductivity += r * faceConductivity[faceNode];
          temperature += r * nodalTemperature[node];
          temperatureBc += r * faceTemperatureBc[faceNode];
          for (int j = 0; j < nDim; ++j) {
            inverseLength += dndx(ip, node, j) * normal[j];
          }
        }

        // lambda |A|
        const double penalty = penaltyFactor * conductivity * inverseLength * aMag;

        // q |A| and its derivatives.
        double flux = penalty * (temperature - temperatureBc);
        double dFlux[numRows] = {};
        for (int node = 0; node < nodesPerElement; ++node) {
          for (int j = 0; j < nDim; ++j) {
            dFlux[node] -= conductivity * dndx(ip, node, j) * areaVec(ip, j);
          }
          flux += dFlux[node] * nodalTemperature[node];
        }
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          dFlux[Element::side_node_ordinal(faceOrdinal, faceNode)] +=
            penalty * shapeFcn(ip, faceNode);
        }

        for (int ir = 0; ir < nodesPerFace; ++ir) {
          const double w = shapeFcn(ip, ir);
          const int row = Element::side_node_ordinal(faceOrdinal, ir);
          rhs[row] -= w * flux;
          for (int node = 0; node < nodesPerElement; ++node) {
            lhs[row * numRows + node] += w * dFlux[node];
          }
        }
      }

      // Add the contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleDiffusionFemPenaltyWallAlg::
AssembleDiffusionFemPenaltyWallAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& temperature,
  stk::mesh::Field<double>& temperatureBc,
  stk::mesh::Field<double>& conductivity,
  const double penaltyFactor)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    temperature_(temperature),
    temperatureBc_(temperatureBc),
    conductivity_(conductivity),
    penaltyFactor_(penaltyFactor)
{
  // nothing to do
}

void
AssembleDiffusionFemPenaltyWallAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleDiffusionFemPenaltyWallAlg::execute()
{
  dispatch_face_element();
}

template <typename FaceTraits, typename ElemTraits>
void
AssembleDiffusionFemPenaltyWallAlg::execute_face_element(
  const stk::mesh::Selector& selector)
{
  using FaceElement = typename FaceTraits::Fem;
  using Element = typename ElemTraits::Fem;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureData =
    temperature_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto temperatureBcData =
    temperatureBc_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto conductivityData =
    conductivity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  const double penaltyFactor = penaltyFactor_;

  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::template face_dndx_scratch_size<FaceElement>()
    + FaceElement::coordinates_scratch_size()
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

      assemble_diffusion_fem_penalty_wall<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        temperatureData,
        temperatureBcData,
        conductivityData,
        linsysHandle,
        penaltyFactor,
        bucketId);
    });
}

} // namespace mare
