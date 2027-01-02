/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "penalty/AssembleMomentumPenaltyVelocityFemAlg.h"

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
void assemble_momentum_penalty_velocity_fem(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& velocityData,
  const auto& velocityBcData,
  const auto& massVelocityBcData,
  const auto& densityData,
  const auto& viscosityData,
  const auto& linsys,
  const double penaltyFactor,
  const double divUScaling,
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
      double nodalVelocity[nodesPerElement * nDim];

      for (int node = 0; node < nodesPerElement; ++node) {
        auto velocity = velocityData.entity_values(nodes[node]);
        auto coord = coordinatesData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          nodalVelocity[node * nDim + dim] = velocity(c);
        }
      }

      // Gather the face's, in side order so the area vector points outward.
      double faceVelocityBc[nodesPerFace * nDim];
      double faceMassVelocityBc[nodesPerFace * nDim];
      double faceDensity[nodesPerFace];
      double faceViscosity[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        auto velocityBc = velocityBcData.entity_values(nodes[node]);
        auto massVelocityBc = massVelocityBcData.entity_values(nodes[node]);
        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
          faceVelocityBc[faceNode * nDim + dim] = velocityBc(c);
          faceMassVelocityBc[faceNode * nDim + dim] = massVelocityBc(c);
        }
        faceDensity[faceNode] =
          densityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
        faceViscosity[faceNode] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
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

        // mu, u, u_spec and the specified mass flow at the ip.
        double mu = 0.0;
        double u[nDim] = {};
        double uSpec[nDim] = {};
        double mdot = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          const double r = shapeFcn(ip, faceNode);
          mu += r * faceViscosity[faceNode];
          for (int j = 0; j < nDim; ++j) {
            u[j] += r * nodalVelocity[node * nDim + j];
            uSpec[j] += r * faceVelocityBc[faceNode * nDim + j];
            mdot += r * faceDensity[faceNode]
              * faceMassVelocityBc[faceNode * nDim + j] * areaVec(ip, j);
          }
        }

        double inverseLength = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
          for (int j = 0; j < nDim; ++j) {
            inverseLength += dndx(ip, node, j) * normal[j];
          }
        }

        // lambda |A|
        const double penalty = penaltyFactor * mu * inverseLength * aMag;

        // du_i/dx_j A_j, du_j/dx_i A_j and div(u) at the ip.
        double dudn[nDim] = {};
        double dundx[nDim] = {};
        double divU = 0.0;
        double dndn[nodesPerElement] = {};
        for (int node = 0; node < nodesPerElement; ++node) {
          for (int j = 0; j < nDim; ++j) {
            dndn[node] += dndx(ip, node, j) * areaVec(ip, j);
            divU += dndx(ip, node, j) * nodalVelocity[node * nDim + j];
          }
          for (int i = 0; i < nDim; ++i) {
            dudn[i] += dndn[node] * nodalVelocity[node * nDim + i];
            for (int j = 0; j < nDim; ++j) {
              dundx[i] += dndx(ip, node, i)
                * nodalVelocity[node * nDim + j] * areaVec(ip, j);
            }
          }
        }

        for (int ir = 0; ir < nodesPerFace; ++ir) {
          const double w = shapeFcn(ip, ir);
          for (int i = 0; i < nDim; ++i) {
            const int row =
              Element::side_node_ordinal(faceOrdinal, ir) * nDim + i;

            rhs[row] -= w * (
              mdot * uSpec[i]
              - mu * (dudn[i] + dundx[i])
              + 2.0 / 3.0 * mu * divU * divUScaling * areaVec(ip, i)
              + penalty * (u[i] - uSpec[i]));

            for (int node = 0; node < nodesPerElement; ++node) {
              lhs[row * numRows + node * nDim + i] -= w * mu * dndn[node];
              for (int j = 0; j < nDim; ++j) {
                lhs[row * numRows + node * nDim + j] -=
                  w * mu * dndx(ip, node, i) * areaVec(ip, j);
              }
            }

            for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
              const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
              lhs[row * numRows + node * nDim + i] +=
                w * penalty * shapeFcn(ip, faceNode);
            }
          }
        }
      }

      // Add the contribution into the linear system.
      linsys.template sum_into<nodesPerElement, nDim>(nodes, lhs, rhs);
    });
}

} // namespace

AssembleMomentumPenaltyVelocityFemAlg::
AssembleMomentumPenaltyVelocityFemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  LinearSystem& linsys,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& velocityBc,
  stk::mesh::Field<double>& massVelocityBc,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& viscosity,
  const double penaltyFactor,
  const double divUScaling)
  : TopologyDispatch(bulk, part, linsys),
    coordinates_(coordinates),
    velocity_(velocity),
    velocityBc_(velocityBc),
    massVelocityBc_(massVelocityBc),
    density_(density),
    viscosity_(viscosity),
    penaltyFactor_(penaltyFactor),
    divUScaling_(divUScaling)
{
  // nothing to do
}

void
AssembleMomentumPenaltyVelocityFemAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleMomentumPenaltyVelocityFemAlg::execute()
{
  dispatch_face_element();
}

template <typename FaceTraits, typename ElemTraits>
void
AssembleMomentumPenaltyVelocityFemAlg::execute_face_element(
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

  auto viscosityData =
    viscosity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

  const double penaltyFactor = penaltyFactor_;
  const double divUScaling = divUScaling_;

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

      assemble_momentum_penalty_velocity_fem<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        velocityData,
        velocityBcData,
        massVelocityBcData,
        densityData,
        viscosityData,
        linsysHandle,
        penaltyFactor,
        divUScaling,
        bucketId);
    });
}

} // namespace mare
