/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "gradient/ComputeNodalGradPressureScsOpenAlg.h"
#include "physics_helper/OpenPressureBip.h"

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

template <typename Element>
KOKKOS_FUNCTION
void compute_open_face_pressure_gradient(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& dualNodalVolumeData,
  const auto& densityData,
  const auto& velocityData,
  const auto& pressureBcData,
  const auto& totalPressureFactorData,
  auto& dpdxData,
  const unsigned bucketId)
{
  // Number of faces in this face-rank bucket.
  const stk::mesh::EntityIdx numFaces =
    ngpMesh.get_bucket(stk::topology::FACE_RANK, bucketId).size();

  // Allocate per-thread scratch once; it is reused for every face this
  // thread processes.
  const std::size_t coordinatesBytes =
    Element::coordinates_scratch_size();

  const std::size_t areaVecBytes =
    Element::area_vec_scratch_size();

  const std::size_t shapeFcnBytes =
    Element::shape_fcn_scratch_size();

  double* ptr =
    static_cast<double*>(
      team.thread_scratch(0).get_shmem(
        coordinatesBytes +
        areaVecBytes +
        shapeFcnBytes));

  // Map scratch memory to the face data structures.
  typename Element::CoordinatesView coordinates(
    ptr,
    Element::nodesPerElement,
    Element::spatialDim);

  ptr += coordinatesBytes / sizeof(double);

  typename Element::AreaVecView areaVec(
    ptr,
    Element::numScsIp,
    Element::numIpInterfaces,
    Element::spatialDim);

  ptr += areaVecBytes / sizeof(double);

  typename Element::ShapeFcnView shapeFcn(
    ptr,
    Element::numScsIp,
    Element::nodesPerElement);

  // The shape functions at the SCS integration points do not depend on the
  // face, so they are filled once per thread.
  Element::shape_fcn(shapeFcn);

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numFaces),
    [&](const stk::mesh::EntityIdx face)
    {
      // Get the face's connected nodes.
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(
            stk::topology::FACE_RANK,
            bucketId)
          .get_nodes(
            static_cast<int>(face));

      constexpr int nDim = Element::spatialDim;

      // Gather face data.
      double invDualNodalVolume[Element::nodesPerElement];
      double density[Element::nodesPerElement];
      double velocity[Element::nodesPerElement * nDim];
      double pressureBc[Element::nodesPerElement];
      double totalPressureFactor[Element::nodesPerElement];

      for (int node = 0; node < Element::nodesPerElement; ++node) {

        auto coord = coordinatesData.entity_values(nodes[node]);
        auto u = velocityData.entity_values(nodes[node]);

        for (int dim = 0; dim < nDim; ++dim) {
          const stk::mesh::ComponentIdx c(dim);
          coordinates(node, dim) = coord(c);
          velocity[node * nDim + dim] = u(c);
        }

        invDualNodalVolume[node] =
          1.0 / dualNodalVolumeData.entity_values(nodes[node])(0_comp);
        density[node] = densityData.entity_values(nodes[node])(0_comp);
        pressureBc[node] = pressureBcData.entity_values(nodes[node])(0_comp);
        totalPressureFactor[node] =
          totalPressureFactorData.entity_values(nodes[node])(0_comp);
      }

      // Compute face geometry.
      Element::determinant(coordinates,
                           areaVec);

      // Accumulate the face contribution at each
      // SCS integration point.
      double localGradient[Element::nodesPerElement][nDim] = {};

      for (int ip = 0; ip < Element::numScsIp; ++ip) {

        double rhoIp = 0.0;
        double pBcIp = 0.0;
        double totalPressureFactorIp = 0.0;
        double uIp[nDim] = {};
        for (int ic = 0; ic < Element::nodesPerElement; ++ic) {
          const double r = shapeFcn(ip, ic);
          rhoIp += r * density[ic];
          pBcIp += r * pressureBc[ic];
          totalPressureFactorIp += r * totalPressureFactor[ic];
          for (int dim = 0; dim < nDim; ++dim) {
            uIp[dim] += r * velocity[ic * nDim + dim];
          }
        }

        for (int s = 0; s < Element::numIpInterfaces; ++s) {

          // The node that owns this interface.
          const int iNode = Element::ip_node(ip, s);

          const double weight = invDualNodalVolume[iNode];

          // Open pressure: static, or total where the flow enters if requested.
          const double sign = Element::area_sign(ip, s);
          double outwardArea[nDim];
          for (int dim = 0; dim < nDim; ++dim) {
            outwardArea[dim] = sign * areaVec(ip, s, dim);
          }
          const double pOpenIp =
            open_pressure_bip<nDim>(
              pBcIp, totalPressureFactorIp, rhoIp, uIp, outwardArea);

          for (int dim = 0; dim < nDim; ++dim) {
            localGradient[iNode][dim] += pOpenIp * areaVec(ip, s, dim) * weight;
          }
        }
      }

      // Accumulate the face contribution into the
      // nodal gradient field.
      for (int node = 0; node < Element::nodesPerElement; ++node) {
        auto grad = dpdxData.entity_values(nodes[node]);

        for (int dim = 0; dim < Element::spatialDim; ++dim) {
          Kokkos::atomic_add(&grad(stk::mesh::ComponentIdx(dim)),
                             localGradient[node][dim]);
        }
      }
    });
}

} // namespace

ComputeNodalGradPressureScsOpenAlg::
ComputeNodalGradPressureScsOpenAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& dualNodalVolume,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& pressureBc,
  stk::mesh::Field<double>& totalPressureFactor,
  stk::mesh::Field<double>& dpdx)
  : TopologyDispatch(bulk, part),
    coordinates_(coordinates),
    dualNodalVolume_(dualNodalVolume),
    density_(density),
    velocity_(velocity),
    pressureBc_(pressureBc),
    totalPressureFactor_(totalPressureFactor),
    dpdx_(dpdx)
{
  // nothing to do
}

void
ComputeNodalGradPressureScsOpenAlg::execute()
{
  // dpdx is neither zeroed nor summed here; the owning driver does
  // both. This algorithm only adds the boundary-face contribution.
  dispatch_face();
}


template <typename Traits>
void
ComputeNodalGradPressureScsOpenAlg::execute_face(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Scs;

  // Update the NGP mesh.
  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  // Input fields are read-only dependencies.
  auto coordinatesData =
    coordinates_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto dualNodalVolumeData =
    dualNodalVolume_.data<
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

  auto pressureBcData =
    pressureBc_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  auto totalPressureFactorData =
    totalPressureFactor_.data<
      stk::mesh::ReadOnly,
      DeviceSpace>();

  // Output field is read-write.
  auto dpdxData =
    dpdx_.data<
      stk::mesh::ReadWrite,
      DeviceSpace>();

  // Get the face bucket IDs selected by this topology.
  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(
      stk::topology::FACE_RANK,
      selector);

  const unsigned numBuckets =
    bucketIds.size();

  // Allocate only the scratch required by this algorithm.
  const std::size_t scratchBytes =
    Element::coordinates_scratch_size()
    + Element::area_vec_scratch_size()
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

      compute_open_face_pressure_gradient<Element>(
        team,
        ngpMesh,
        coordinatesData,
        dualNodalVolumeData,
        densityData,
        velocityData,
        pressureBcData,
        totalPressureFactorData,
        dpdxData,
        bucketId);
    });
}

} // namespace mare
