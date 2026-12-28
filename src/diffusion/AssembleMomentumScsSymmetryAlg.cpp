/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "diffusion/AssembleMomentumScsSymmetryAlg.h"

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
void assemble_symmetry_momentum_flux(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& velocityData,
  const auto& viscosityData,
  const double divUScaling,
  const auto& linsys,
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

      // Face coordinates and viscosity in side order, so the area vector
      // points outward.
      double faceViscosity[nodesPerFace];

      for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
        const int node = Element::side_node_ordinal(faceOrdinal, faceNode);
        for (int dim = 0; dim < spatialDim; ++dim) {
          faceCoordinates(faceNode, dim) = coordinates(node, dim);
        }
        faceViscosity[faceNode] =
          viscosityData.entity_values(nodes[node])(stk::mesh::ComponentIdx(0));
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

        // Viscosity at the ip.
        double viscosity = 0.0;
        for (int faceNode = 0; faceNode < nodesPerFace; ++faceNode) {
          viscosity += shapeFcn(ip, faceNode) * faceViscosity[faceNode];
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

          // Unit normal of this interface; its sign does not enter n_i n_l.
          double aMag = 0.0;
          for (int dim = 0; dim < spatialDim; ++dim) {
            aMag += areaVec(ip, s, dim) * areaVec(ip, s, dim);
          }
          aMag = Kokkos::sqrt(aMag);

          double normal[spatialDim];
          for (int dim = 0; dim < spatialDim; ++dim) {
            normal[dim] = areaVec(ip, s, dim) / aMag;
          }

          for (int i = 0; i < spatialDim; ++i) {

            const int row = nearestNode * spatialDim + i;

            // F_i = 2/3 mu div(u) A_i - n_i n_l mu (du_l/dx_j + du_j/dx_l) A_j;
            // div(u) part explicit
            double intFlux =
              2.0 / 3.0 * viscosity * divU * areaVec(ip, s, i) * divUScaling;

            for (int node = 0; node < nodesPerElement; ++node) {

              // dN/dx_j A_j and n_l dN/dx_l
              double dndxDotArea = 0.0;
              double normalDndx = 0.0;
              for (int l = 0; l < spatialDim; ++l) {
                dndxDotArea += dndx(ip, node, l) * areaVec(ip, s, l);
                normalDndx += normal[l] * dndx(ip, node, l);
              }

              for (int l = 0; l < spatialDim; ++l) {

                // -mu n_i n_l du_l/dx_j A_j; column (node, l)
                const double lhsfacN =
                  -viscosity * normal[i] * normal[l] * dndxDotArea;

                // -mu n_i n_l du_j/dx_l A_j; column (node, j = l)
                const double lhsfacT =
                  -viscosity * normal[i] * normalDndx * areaVec(ip, s, l);

                const double lhsfac = lhsfacN + lhsfacT;
                intFlux += lhsfac * nodalVelocity[node * spatialDim + l];
                lhs[row * numRows + node * spatialDim + l] += lhsfac;
              }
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

AssembleMomentumScsSymmetryAlg::
AssembleMomentumScsSymmetryAlg(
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
AssembleMomentumScsSymmetryAlg::initialize_connectivity()
{
  linsys_.build_face_elem_to_node_graph(partVec_);
}

void
AssembleMomentumScsSymmetryAlg::execute()
{
  dispatch_face_element();
}

template <typename FaceTraits, typename ElemTraits>
void
AssembleMomentumScsSymmetryAlg::execute_face_element(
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

  auto viscosityData =
    viscosity_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Device-callable view of the linear system, valid after finalize().
  auto linsysHandle = linsys_.device_handle();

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

      assemble_symmetry_momentum_flux<FaceElement, Element>(
        team,
        ngpMesh,
        coordinatesData,
        velocityData,
        viscosityData,
        divUScaling,
        linsysHandle,
        bucketId);
    });
}

} // namespace mare
