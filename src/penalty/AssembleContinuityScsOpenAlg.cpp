/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "penalty/AssembleContinuityScsOpenAlg.h"
#include "physics_helper/OpenMassFluxBip.h"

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

template <typename FaceElement, typename Element>
KOKKOS_FUNCTION
void assemble_open_continuity(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& velocityData,
  const auto& pressureData,
  const auto& pressureBcData,
  const auto& totalPressureFactorData,
  const auto& dpdxData,
  const auto& linsys,
  const double tau,
  const double penaltyFactor,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int numFaceIp = FaceElement::numScsIp;
  constexpr int nDim = Element::spatialDim;

  // Number of faces in this face-rank bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Per-thread scratch, reused for every face this thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t faceDndxBytes =
    Element::template face_dndx_scratch_size<FaceElement>();

  const std::size_t faceCoordinatesBytes =
    FaceElement::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    FaceElement::area_vec_scratch_size();

  const std::size_t shapeFcnBytes =
    FaceElement::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        faceDndxBytes +
        faceCoordinatesBytes +
        areaVecBytes +
        shapeFcnBytes));

  typename Element::CoordinatesView coordinates(
    ptr,
    nodesPerElement,
    nDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::DndxView dndx(
    ptr,
    numFaceIp,
    nodesPerElement,
    nDim);

  ptr += faceDndxBytes / sizeof(double);

  typename FaceElement::CoordinatesView faceCoordinates(
    ptr,
    nodesPerFace,
    nDim);

  ptr += faceCoordinatesBytes / sizeof(double);

  typename FaceElement::AreaVecView areaVec(
    ptr,
    numFaceIp,
    FaceElement::numIpInterfaces,
    nDim);

  ptr += areaVecBytes / sizeof(double);

  typename FaceElement::ShapeFcnView shapeFcn(
    ptr,
    numFaceIp,
    nodesPerFace);

  // The face shape functions at the integration points do not depend on the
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

      // Gather element coordinates and pressure.
      double nodalPressure[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          coordinates(node, dim) = coord(stk::mesh::ComponentIdx(dim));
        }
        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Face coordinates, density, velocity, G p and specified pressure in
      // side order, so the area vector points outward.
      double faceDensity[nodesPerFace];
      double faceVelocity[nodesPerFace * nDim];
      double faceGjp[nodesPerFace * nDim];
      double facePressureBc[nodesPerFace];
      double faceTotalPressureFactor[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        auto velocity = velocityData.entity_values(nodes[node]);
        auto gjp = dpdxData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
          faceVelocity[faceNode * nDim + dim] = velocity(c);
          faceGjp[faceNode * nDim + dim] = gjp(c);
        }
        faceDensity[faceNode] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        facePressureBc[faceNode] =
          pressureBcData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        faceTotalPressureFactor[faceNode] =
          totalPressureFactorData.entity_values(nodes[node])(
            stk::mesh::ComponentIdx(0));
      }

      // Face geometry and element gradients at the face integration points.
      FaceElement::determinant(faceCoordinates,
                               areaVec);

      Element::template face_grad_op<FaceElement>(faceOrdinal,
                                                  coordinates,
                                                  dndx);

      double lhs[nodesPerElement * nodesPerElement] = {};
      double rhs[nodesPerElement] = {};

      for (int ip = 0; ip < numFaceIp; ++ip) {

        // Outward unit normal, shared by the interfaces of the ip.
        double aMagIp = 0.0;
        for (int j = 0; j < nDim; ++j) {
          aMagIp += areaVec(ip, 0, j) * areaVec(ip, 0, j);
        }
        aMagIp = Kokkos::sqrt(aMagIp) * FaceElement::area_sign(ip, 0);
        double normal[nDim];
        for (int j = 0; j < nDim; ++j) {
          normal[j] = areaVec(ip, 0, j) / aMagIp;
        }

        // Open mass flux, penalty included.
        double massFlux[nDim];
        open_mass_flux_bip<FaceElement, Element>(
          ip, faceOrdinal, shapeFcn, dndx, normal, tau, penaltyFactor,
          faceDensity, faceVelocity, faceGjp, nodalPressure,
          facePressureBc, faceTotalPressureFactor, massFlux);

        const double lambda = open_penalty_bip<FaceElement, Element>(
          ip, faceOrdinal, dndx, normal, penaltyFactor);

        for (int s = 0; s < FaceElement::numIpInterfaces; ++s) {

          const int nearestNode =
            Element::template face_ip_node<FaceElement>(faceOrdinal, ip, s);

          // element-based gradient
          for (int node = 0; node < nodesPerElement; ++node) {
            double lhsfac = 0.0;
            for (int j = 0; j < nDim; ++j) {
              lhsfac -= dndx(ip, node, j) * areaVec(ip, s, j);
            }
            lhs[nearestNode * nodesPerElement + node] += lhsfac;
          }

          // Signed area magnitude of this interface.
          double aMag = 0.0;
          for (int j = 0; j < nDim; ++j) {
            aMag += areaVec(ip, s, j) * normal[j];
          }

          // face-based penalty
          for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
            const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
            lhs[nearestNode * nodesPerElement + node] +=
              lambda * aMag * shapeFcn(ip, faceNode);
          }

          // residual
          double mdot = 0.0;
          for (int j = 0; j < nDim; ++j) {
            mdot += massFlux[j] * areaVec(ip, s, j);
          }
          rhs[nearestNode] -= mdot / tau;
        }
      }

      // Add the face contribution into the linear system.
      linsys.template sum_into<nodesPerElement>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleContinuityScsOpenAlg::
AssembleContinuityScsOpenAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& pressure,
  stk::mesh::Field<double>& pressureBc,
  stk::mesh::Field<double>& totalPressureFactor,
  stk::mesh::Field<double>& dpdx,
  const TimeState& timeState,
  const double penaltyFactor)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    velocity_(velocity),
    pressure_(pressure),
    pressureBc_(pressureBc),
    totalPressureFactor_(totalPressureFactor),
    dpdx_(dpdx),
    timeState_(timeState),
    penaltyFactor_(penaltyFactor)
{
  // nothing to do
}

void
AssembleContinuityScsOpenAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleContinuityScsOpenAlg::execute()
{
  dispatch_face_element();
}


template <typename FaceTraits, typename ElemTraits>
void
AssembleContinuityScsOpenAlg::execute_face_element(
  const stk::mesh::Selector& selector)
{
  using FaceElement = typename FaceTraits::Scs;
  using Element = typename ElemTraits::Scs;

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

  auto pressureBcData =
    pressureBc_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto totalPressureFactorData =
    totalPressureFactor_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dpdxData =
    dpdx_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  const double tau = timeState_.timeStep;
  const double penaltyFactor = penaltyFactor_;

  // Get the face bucket IDs of the selected faces.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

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

      assemble_open_continuity<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        velocityData,
        pressureData,
        pressureBcData,
        totalPressureFactorData,
        dpdxData,
        linsysHandle,
        tau,
        penaltyFactor,
        bucketId);
    });
}

} // namespace mare
