/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "advection/AssembleMomentumAdvectionScsOpenAlg.h"
#include "physics_helper/OpenPressureBip.h"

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
void assemble_open_momentum_advection(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& densityData,
  const auto& velocityData,
  const auto& velocityLaggedData,
  const auto& openVelocityBcData,
  const auto& pressureData,
  const auto& pressureBcData,
  const auto& totalPressureFactorData,
  const auto& dpdxLaggedData,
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

      // Face coordinates, density, velocity, lagged velocity, specified
      // velocity, lagged G p and specified pressure in side order, so the
      // area vector points outward.
      double faceDensity[nodesPerFace];
      double faceVelocity[nodesPerFace * nDim];
      double faceVelocityLagged[nodesPerFace * nDim];
      double faceVelocityBc[nodesPerFace * nDim];
      double faceGjpLagged[nodesPerFace * nDim];
      double facePressureBc[nodesPerFace];
      double faceTotalPressureFactor[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        auto velocity = velocityData.entity_values(nodes[node]);
        auto velocityLagged = velocityLaggedData.entity_values(nodes[node]);
        auto velocityBc = openVelocityBcData.entity_values(nodes[node]);
        auto gjp = dpdxLaggedData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
          faceVelocity[faceNode * nDim + dim] = velocity(c);
          faceVelocityLagged[faceNode * nDim + dim] = velocityLagged(c);
          faceVelocityBc[faceNode * nDim + dim] = velocityBc(c);
          faceGjpLagged[faceNode * nDim + dim] = gjp(c);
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

      constexpr int numRows = nodesPerElement * nDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < numFaceIp; ++ip) {

        // rho, u, lagged u, lagged rho u, specified u, lagged G p, p and p_bc at
        // the ip; dp/dx from the element.
        double rhoBip = 0.0;
        double pBip = 0.0;
        double pBcBip = 0.0;
        double totalPressureFactorBip = 0.0;
        double uBip[nDim] = {};
        double uLaggedBip[nDim] = {};
        double uSpecBip[nDim] = {};
        double massFlux[nDim] = {};
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const double r = shapeFcn(ip, faceNode);
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          rhoBip += r * faceDensity[faceNode];
          pBip += r * nodalPressure[node];
          pBcBip += r * facePressureBc[faceNode];
          totalPressureFactorBip += r * faceTotalPressureFactor[faceNode];
          for (int j = 0; j < nDim; ++j) {
            uBip[j] += r * faceVelocity[faceNode * nDim + j];
            uLaggedBip[j] += r * faceVelocityLagged[faceNode * nDim + j];
            uSpecBip[j] += r * faceVelocityBc[faceNode * nDim + j];
            massFlux[j] += r * (faceDensity[faceNode] * faceVelocityLagged[faceNode * nDim + j]
              + tau * faceGjpLagged[faceNode * nDim + j]);
          }
        }
        for (int node = 0; node < nodesPerElement; ++node) {
          for (int j = 0; j < nDim; ++j) {
            massFlux[j] -= tau * dndx(ip, node, j) * nodalPressure[node];
          }
        }

        for (int s = 0; s < FaceElement::numIpInterfaces; ++s) {

          const int nearestNode =
            Element::template face_ip_node<FaceElement>(faceOrdinal, ip, s);

          // Signed area magnitude of this interface, its outward area and
          // the outward unit normal.
          const double sign = FaceElement::area_sign(ip, s);
          double aMag = 0.0;
          double area[nDim];
          double outwardArea[nDim];
          for (int dim = 0; dim < nDim; ++dim) {
            area[dim] = areaVec(ip, s, dim);
            outwardArea[dim] = sign * area[dim];
            aMag += area[dim] * area[dim];
          }
          aMag = Kokkos::sqrt(aMag) * sign;

          double normal[nDim];
          for (int dim = 0; dim < nDim; ++dim) {
            normal[dim] = area[dim] / aMag;
          }

          // 1/L = sum_faceNodes dN/dx_j A_j / |A|
          double inverseLength = 0.0;
          for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
            const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
            for (int dim = 0; dim < nDim; ++dim) {
              inverseLength += dndx(ip, node, dim) * area[dim];
            }
          }
          inverseLength /= aMag;

          // Open pressure: static, or total where the flow enters if requested.
          const double pOpenBip = open_pressure_bip<nDim>(
            pBcBip, totalPressureFactorBip, rhoBip, uLaggedBip, outwardArea);

          // Open mass flow, with the pressure penalty of continuity.
          double mdot =
            tau * penaltyFactor * inverseLength * aMag * (pBip - pOpenBip);
          for (int j = 0; j < nDim; ++j) {
            mdot += massFlux[j] * area[j];
          }

          const bool leaving = sign * mdot > 0.0;

          // Entering: normal velocity from mdot, tangential from the
          // specified velocity.
          const double uEntrain = mdot / (rhoBip * aMag);
          double uSpecNormal = 0.0;
          for (int j = 0; j < nDim; ++j) {
            uSpecNormal += uSpecBip[j] * normal[j];
          }

          for (int i = 0; i < nDim; ++i) {

            const int row = nearestNode * nDim + i;

            const double uAdvected = leaving
              ? uBip[i]
              : uEntrain * normal[i] + uSpecBip[i] - uSpecNormal * normal[i];

            // flux
            rhs[row] -= mdot * uAdvected + pOpenBip * area[i];

            // d(mdot u_i)/du_i, leaving only
            if (leaving) {
              for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
                const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
                lhs[row * numRows + node * nDim + i] +=
                  mdot * shapeFcn(ip, faceNode);
              }
            }
          }
        }
      }

      // Add the face contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleMomentumAdvectionScsOpenAlg::
AssembleMomentumAdvectionScsOpenAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& velocityLagged,
  stk::mesh::Field<double>& openVelocityBc,
  stk::mesh::Field<double>& pressure,
  stk::mesh::Field<double>& pressureBc,
  stk::mesh::Field<double>& totalPressureFactor,
  stk::mesh::Field<double>& dpdxLagged,
  const TimeState& timeState,
  const double penaltyFactor)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    density_(density),
    velocity_(velocity),
    velocityLagged_(velocityLagged),
    openVelocityBc_(openVelocityBc),
    pressure_(pressure),
    pressureBc_(pressureBc),
    totalPressureFactor_(totalPressureFactor),
    dpdxLagged_(dpdxLagged),
    timeState_(timeState),
    penaltyFactor_(penaltyFactor)
{
  // nothing to do
}

void
AssembleMomentumAdvectionScsOpenAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleMomentumAdvectionScsOpenAlg::execute()
{
  dispatch_face_element();
}


template <typename FaceTraits, typename ElemTraits>
void
AssembleMomentumAdvectionScsOpenAlg::execute_face_element(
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

  auto velocityLaggedData =
    velocityLagged_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto openVelocityBcData =
    openVelocityBc_.data<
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

  auto dpdxLaggedData =
    dpdxLagged_.data<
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

      assemble_open_momentum_advection<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        densityData,
        velocityData,
        velocityLaggedData,
        openVelocityBcData,
        pressureData,
        pressureBcData,
        totalPressureFactorData,
        dpdxLaggedData,
        linsysHandle,
        tau,
        penaltyFactor,
        bucketId);
    });
}

} // namespace mare
