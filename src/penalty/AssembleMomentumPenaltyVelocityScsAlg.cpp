/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "penalty/AssembleMomentumPenaltyVelocityScsAlg.h"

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

template <typename FaceElement, typename Element>
KOKKOS_FUNCTION
void assemble_penalty_velocity(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& velocityData,
  const auto& velocityBcData,
  const auto& massVelocityBcData,
  const auto& densityData,
  const auto& pressureData,
  const auto& viscosityData,
  const auto& linsys,
  const double penaltyFactor,
  const double divUScaling,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int nodesPerFace = FaceElement::nodesPerElement;
  constexpr int numFaceIp = FaceElement::numScsIp;
  constexpr int spatialDim = Element::spatialDim;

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
    spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::DndxView dndx(
    ptr,
    numFaceIp,
    nodesPerElement,
    spatialDim);

  ptr += faceDndxBytes / sizeof(double);

  typename FaceElement::CoordinatesView faceCoordinates(
    ptr,
    nodesPerFace,
    spatialDim);

  ptr += faceCoordinatesBytes / sizeof(double);

  typename FaceElement::AreaVecView areaVec(
    ptr,
    numFaceIp,
    FaceElement::numIpInterfaces,
    spatialDim);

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

      // Gather element coordinates and velocity.
      double nodalVelocity[nodesPerElement * spatialDim];

      for (int node = 0; node < nodesPerElement; ++node) {

        auto coord =
          coordinatesData.entity_values(nodes[node]);

        auto velocity =
          velocityData.entity_values(nodes[node]);

        for (int dim = 0; dim < spatialDim; ++dim) {
          coordinates(node, dim) =
            coord(stk::mesh::ComponentIdx(dim));
          nodalVelocity[node * spatialDim + dim] =
            velocity(stk::mesh::ComponentIdx(dim));
        }
      }

      // Face coordinates, viscosity, pressure, specified velocity and rho u of
      // the mass flow in side order, so the area vector points outward.
      double faceViscosity[nodesPerFace];
      double facePressure[nodesPerFace];
      double faceRhoU[nodesPerFace * spatialDim];
      double faceVelocityBc[nodesPerFace * spatialDim];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        auto velocityBc = velocityBcData.entity_values(nodes[node]);
        auto massVelocityBc = massVelocityBcData.entity_values(nodes[node]);
        const double density =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        for (int dim = 0; dim < spatialDim; ++dim) {
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
          faceVelocityBc[faceNode * spatialDim + dim] =
            velocityBc(stk::mesh::ComponentIdx(dim));
          faceRhoU[faceNode * spatialDim + dim] =
            density * massVelocityBc(stk::mesh::ComponentIdx(dim));
        }
        faceViscosity[faceNode] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        facePressure[faceNode] =
          pressureData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
      }

      // Face geometry and element gradients at the face integration points.
      FaceElement::determinant(faceCoordinates,
                               areaVec);

      Element::template face_grad_op<FaceElement>(faceOrdinal,
                                                  coordinates,
                                                  dndx);

      constexpr int numRows = nodesPerElement * spatialDim;
      double lhs[numRows * numRows] = {};
      double rhs[numRows] = {};

      for (int ip = 0; ip < numFaceIp; ++ip) {

        // Viscosity, pressure, velocity, specified velocity and rho u at the ip.
        double viscosity = 0.0;
        double pressureBip = 0.0;
        double velocityBip[spatialDim] = {};
        double velocityBcBip[spatialDim] = {};
        double rhoUBip[spatialDim] = {};
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          const double r = shapeFcn(ip, faceNode);
          viscosity += r * faceViscosity[faceNode];
          pressureBip += r * facePressure[faceNode];
          for (int dim = 0; dim < spatialDim; ++dim) {
            velocityBip[dim] += r * nodalVelocity[node * spatialDim + dim];
            velocityBcBip[dim] += r * faceVelocityBc[faceNode * spatialDim + dim];
            rhoUBip[dim] += r * faceRhoU[faceNode * spatialDim + dim];
          }
        }

        // div(u) from the element gradient at the ip.
        double divU = 0.0;
        for (int node = 0; node < nodesPerElement; ++node) {
          for (int dim = 0; dim < spatialDim; ++dim) {
            divU += dndx(ip, node, dim) * nodalVelocity[node * spatialDim + dim];
          }
        }

        for (int s = 0; s < FaceElement::numIpInterfaces; ++s) {

          const int nearestNode =
            Element::template face_ip_node<FaceElement>(faceOrdinal, ip, s);

          // Signed area magnitude of this interface.
          double aMag = 0.0;
          for (int dim = 0; dim < spatialDim; ++dim) {
            aMag += areaVec(ip, s, dim) * areaVec(ip, s, dim);
          }
          aMag = Kokkos::sqrt(aMag) * FaceElement::area_sign(ip, s);

          // 1/L = sum_faceNodes dN/dx_j A_j / |A|
          double inverseLength = 0.0;
          for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
            const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
            for (int dim = 0; dim < spatialDim; ++dim) {
              inverseLength += dndx(ip, node, dim) * areaVec(ip, s, dim);
            }
          }
          inverseLength /= aMag;

          // lambda |A|
          const double penalty =
            penaltyFactor * viscosity * inverseLength * aMag;

          // Specified mass flow.
          double mdot = 0.0;
          for (int dim = 0; dim < spatialDim; ++dim) {
            mdot += rhoUBip[dim] * areaVec(ip, s, dim);
          }

          for (int i = 0; i < spatialDim; ++i) {

            const int row = nearestNode * spatialDim + i;

            // intFlux_i = mdot u_i,spec,bip + p_bip A_i - tau_ij A_j
            //             + lambda (u_i,bip - u_i,spec,bip) |A|;
            // div(u) part explicit
            double intFlux =
              mdot * velocityBcBip[i]
              + pressureBip * areaVec(ip, s, i)
              + penalty * (velocityBip[i] - velocityBcBip[i])
              + 2.0 / 3.0 * viscosity * divU * areaVec(ip, s, i) * divUScaling;

            for (int node = 0; node < nodesPerElement; ++node) {

              // -mu du_i/dx_j A_j; column (node, i)
              double dndxDotArea = 0.0;
              for (int j = 0; j < spatialDim; ++j) {
                dndxDotArea += dndx(ip, node, j) * areaVec(ip, s, j);
              }
              intFlux -= viscosity * dndxDotArea * nodalVelocity[node * spatialDim + i];
              lhs[row * numRows + node * spatialDim + i] -= viscosity * dndxDotArea;

              // -mu du_j/dx_i A_j; column (node, j)
              for (int j = 0; j < spatialDim; ++j) {
                const double lhsfacT =
                  -viscosity * dndx(ip, node, i) * areaVec(ip, s, j);
                intFlux += lhsfacT * nodalVelocity[node * spatialDim + j];
                lhs[row * numRows + node * spatialDim + j] += lhsfacT;
              }
            }

            // face-based penalty
            for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
              const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
              lhs[row * numRows + node * spatialDim + i] +=
                penalty * shapeFcn(ip, faceNode);
            }

            // residual
            rhs[row] -= intFlux;
          }
        }
      }

      // Add the face contribution into the linear system.
      linsys.template sum_into<nodesPerElement, spatialDim>(nodes, lhs, rhs);
    });
}

} // namespace


AssembleMomentumPenaltyVelocityScsAlg::
AssembleMomentumPenaltyVelocityScsAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& velocityBc,
  stk::mesh::Field<double>& massVelocityBc,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& pressure,
  stk::mesh::Field<double>& viscosity,
  const double penaltyFactor,
  const double divUScaling)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    velocity_(velocity),
    velocityBc_(velocityBc),
    massVelocityBc_(massVelocityBc),
    density_(density),
    pressure_(pressure),
    viscosity_(viscosity),
    penaltyFactor_(penaltyFactor),
    divUScaling_(divUScaling)
{
  // nothing to do
}

void
AssembleMomentumPenaltyVelocityScsAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleMomentumPenaltyVelocityScsAlg::execute()
{
  dispatch_face_element();
}


template <typename FaceTraits, typename ElemTraits>
void
AssembleMomentumPenaltyVelocityScsAlg::execute_face_element(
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

  auto velocityData =
    velocity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto velocityBcData =
    velocityBc_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto massVelocityBcData =
    massVelocityBc_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto densityData =
    density_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto pressureData =
    pressure_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  auto viscosityData =
    viscosity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  const double penaltyFactor = penaltyFactor_;
  const double divUScaling = divUScaling_;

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

      assemble_penalty_velocity<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        velocityData,
        velocityBcData,
        massVelocityBcData,
        densityData,
        pressureData,
        viscosityData,
        linsysHandle,
        penaltyFactor,
        divUScaling,
        bucketId);
    });
}

} // namespace mare
