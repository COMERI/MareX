/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "advection/AssembleMomentumAdvectionFemOpenAlg.h"

#include "linear_system/LinearSystem.h"
#include "physics_helper/OpenMassFluxBip.h"
#include "simulation/TimeState.h"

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
void assemble_momentum_advection_fem_open(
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
      double nodalPressure[nodesPerElement];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
        }
        nodalPressure[node] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Gather the face's, in side order so the area vector points outward.
      double faceDensity[nodesPerFace];
      double faceVelocity[nodesPerFace * nDim];
      double faceVelocityLagged[nodesPerFace * nDim];
      double faceOpenVelocityBc[nodesPerFace * nDim];
      double facePressureBc[nodesPerFace];
      double faceTotalPressureFactor[nodesPerFace];
      double faceDpdxLagged[nodesPerFace * nDim];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        auto velocity = velocityData.entity_values(nodes[node]);
        auto velocityLagged = velocityLaggedData.entity_values(nodes[node]);
        auto openVelocityBc = openVelocityBcData.entity_values(nodes[node]);
        auto dpdxLagged = dpdxLaggedData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
          faceVelocity[faceNode * nDim + dim] = velocity(c);
          faceVelocityLagged[faceNode * nDim + dim] = velocityLagged(c);
          faceOpenVelocityBc[faceNode * nDim + dim] = openVelocityBc(c);
          faceDpdxLagged[faceNode * nDim + dim] = dpdxLagged(c);
        }
        faceDensity[faceNode] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        facePressureBc[faceNode] =
          pressureBcData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        faceTotalPressureFactor[faceNode] =
          totalPressureFactorData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Area vectors, and the element's derivatives at the face points.
      FaceElement::determinant(faceCoordinates, areaVec);

      Element::template face_grad_op<FaceElement>(
        faceOrdinal, coordinates, dndx);

      // Matrix and residual at the current solution.
      constexpr int numRows = nodesPerElement * nDim;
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

        // The open mass flux, the same in continuity and momentum.
        double massFlux[nDim];
        open_mass_flux_bip<FaceElement, Element>(
          ip, faceOrdinal, shapeFcn, dndx, normal, tau, penaltyFactor,
          faceDensity, faceVelocityLagged, faceDpdxLagged, nodalPressure,
          facePressureBc, faceTotalPressureFactor, massFlux);

        double mdot = 0.0;
        for (int j = 0; j < nDim; ++j) {
          mdot += massFlux[j] * areaVec(ip, j);
        }

        double rho = 0.0;
        double u[nDim] = {};
        double uSpec[nDim] = {};
        double uSpecNormal = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const double r = shapeFcn(ip, faceNode);
          rho += r * faceDensity[faceNode];
          for (int j = 0; j < nDim; ++j) {
            u[j] += r * faceVelocity[faceNode * nDim + j];
            uSpec[j] += r * faceOpenVelocityBc[faceNode * nDim + j];
            uSpecNormal += r * faceOpenVelocityBc[faceNode * nDim + j] * normal[j];
          }
        }

        const bool leaving = mdot > 0.0;
        const double uEntrain = mdot / (rho * aMag);

        for (int ir = 0; ir < nodesPerFace; ++ir) {
          const double w = shapeFcn(ip, ir);
          for (int i = 0; i < nDim; ++i) {
            const int row =
              Element::side_node_ordinal(faceOrdinal, ir) * nDim + i;

            const double uAdvected = leaving
              ? u[i]
              : uEntrain * normal[i] + uSpec[i] - uSpecNormal * normal[i];
            rhs[row] -= w * mdot * uAdvected;

            // d(mdot u_i)/du_i, leaving only
            if (leaving) {
              for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
                const int node =
                  Element::side_node_ordinal(faceOrdinal, faceNode);
                lhs[row * numRows + node * nDim + i] +=
                  w * mdot * shapeFcn(ip, faceNode);
              }
            }
          }
        }
      }

      // Add the contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleMomentumAdvectionFemOpenAlg::
AssembleMomentumAdvectionFemOpenAlg(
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
AssembleMomentumAdvectionFemOpenAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleMomentumAdvectionFemOpenAlg::execute()
{
  dispatch_face_element();
}

template <typename FaceTraits, typename ElemTraits>
void
AssembleMomentumAdvectionFemOpenAlg::execute_face_element(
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

      assemble_momentum_advection_fem_open<FaceElement, Element>(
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
