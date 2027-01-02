/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "post_processing/ComputeCourantReynoldsScsElemAlg.h"
#include "physics_helper/Gather.h"
#include "simulation/TimeState.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/NgpMesh.hpp>

namespace mare{
namespace{

using ExecSpace = stk::ngp::ExecSpace;
using DeviceSpace = stk::ngp::DeviceSpace;

using TeamPolicy = stk::ngp::TeamPolicy<ExecSpace>;
using TeamHandle = typename TeamPolicy::member_type;

template <typename Element>
KOKKOS_FUNCTION
void compute_element_courant_reynolds(
  const TeamHandle& team,
  const stk::mesh::NgpMesh& ngpMesh,
  const auto& coordinatesData,
  const auto& velocityData,
  const auto& densityData,
  const auto& viscosityData,
  auto& elementCourantData,
  auto& elementReynoldsData,
  const double timeStep,
  const unsigned bucketId)
{
  constexpr int nodesPerElement = Element::nodesPerElement;
  constexpr int spatialDim = Element::spatialDim;

  const stk::mesh::EntityIdx numElements =
    ngpMesh.get_bucket(stk::topology::ELEM_RANK, bucketId).size();

  Kokkos::parallel_for(
    Kokkos::TeamThreadRange(team, 0_entity, numElements),
    [&](const stk::mesh::EntityIdx elem)
    {
      stk::mesh::NgpMesh::ConnectedNodes nodes =
        ngpMesh
          .get_bucket(stk::topology::ELEM_RANK, bucketId)
          .get_nodes(static_cast<int>(elem));

      // Gather coordinates, velocity, density and viscosity.
      double coordinates[nodesPerElement * spatialDim];
      double velocity[nodesPerElement * spatialDim];
      double density[nodesPerElement];
      double viscosity[nodesPerElement];

      gather<nodesPerElement>(
        nodes,
        GatherField{coordinatesData, coordinates},
        GatherField{velocityData, velocity},
        GatherField{densityData, density},
        GatherField{viscosityData, viscosity});

      // Kinematic viscosity.
      double nu[nodesPerElement];
      for (int n = 0; n < nodesPerElement; ++n) {
        nu[n] = viscosity[n] / density[n];
      }

      double courant = 0.0;
      double reynolds = 0.0;

      for (int ip = 0; ip < Element::numScsIp; ++ip) {
        for (int s = 0; s < Element::numIpInterfaces; ++s) {

          const int nodeL = Element::lrscv(ip, s, 0);
          const int nodeR = Element::lrscv(ip, s, 1);

          double udotx = 0.0;
          double dxSq = 0.0;
          for (int d = 0; d < spatialDim; ++d) {
            const int l = nodeL * spatialDim + d;
            const int r = nodeR * spatialDim + d;
            const double dx = coordinates[r] - coordinates[l];
            udotx += 0.5 * (velocity[l] + velocity[r]) * dx;
            dxSq += dx * dx;
          }
          udotx = Kokkos::fabs(udotx);

          const double nuIp = 0.5 * (nu[nodeL] + nu[nodeR]);

          courant = Kokkos::fmax(courant, udotx * timeStep / dxSq);
          reynolds = Kokkos::fmax(reynolds, udotx / (nuIp + 1.0e-16));
        }
      }

      const stk::mesh::FastMeshIndex elemIndex{
        bucketId,
        static_cast<unsigned>(elem)};

      elementCourantData.entity_values(elemIndex)(0_comp) = courant;
      elementReynoldsData.entity_values(elemIndex)(0_comp) = reynolds;
    });
}

} // namespace

ComputeCourantReynoldsScsElemAlg::
ComputeCourantReynoldsScsElemAlg(
  stk::mesh::BulkData& bulk,
  stk::mesh::Part* part,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& velocity,
  stk::mesh::Field<double>& density,
  stk::mesh::Field<double>& viscosity,
  stk::mesh::Field<double>& elementCourant,
  stk::mesh::Field<double>& elementReynolds,
  const TimeState& timeState)
  : TopologyDispatch(bulk, part),
    coordinates_(coordinates),
    velocity_(velocity),
    density_(density),
    viscosity_(viscosity),
    elementCourant_(elementCourant),
    elementReynolds_(elementReynolds),
    timeState_(timeState)
{
  // nothing to do
}

void
ComputeCourantReynoldsScsElemAlg::execute()
{
  dispatch_element();

  // Both numbers are non-negative, so the absolute min and max are the min and
  // max; each reduction includes the parallel reduction over ranks.
  const stk::mesh::Selector owned =
    stk::mesh::Selector(bulk_.mesh_meta_data().locally_owned_part())
    & stk::mesh::selectUnion(partVec_);

  stk::mesh::field_amin<DeviceSpace>(minCourant_, elementCourant_, owned);
  stk::mesh::field_amax<DeviceSpace>(maxCourant_, elementCourant_, owned);
  stk::mesh::field_amin<DeviceSpace>(minReynolds_, elementReynolds_, owned);
  stk::mesh::field_amax<DeviceSpace>(maxReynolds_, elementReynolds_, owned);
}

template <typename Traits>
void
ComputeCourantReynoldsScsElemAlg::execute_element(
  const stk::mesh::Selector& selector)
{
  using Element = typename Traits::Scs;

  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto coordinatesData =
    coordinates_.data<stk::mesh::ReadOnly, DeviceSpace>();
  auto velocityData =
    velocity_.data<stk::mesh::ReadOnly, DeviceSpace>();
  auto densityData =
    density_.data<stk::mesh::ReadOnly, DeviceSpace>();
  auto viscosityData =
    viscosity_.data<stk::mesh::ReadOnly, DeviceSpace>();

  // Every element value is set.
  auto elementCourantData =
    elementCourant_.data<stk::mesh::OverwriteAll, DeviceSpace>();
  auto elementReynoldsData =
    elementReynolds_.data<stk::mesh::OverwriteAll, DeviceSpace>();

  stk::NgpVector<unsigned> bucketIds =
    ngpMesh.get_bucket_ids(stk::topology::ELEM_RANK, selector);

  const unsigned numBuckets = bucketIds.size();
  const double timeStep = timeState_.timeStep;

  // One team corresponds to one bucket.
  Kokkos::parallel_for(
    TeamPolicy(numBuckets, Kokkos::AUTO),
    KOKKOS_LAMBDA(const TeamHandle& team) {
      const unsigned bucketId =
        bucketIds.get<ExecSpace>(team.league_rank());

      compute_element_courant_reynolds<Element>(
        team,
        ngpMesh,
        coordinatesData,
        velocityData,
        densityData,
        viscosityData,
        elementCourantData,
        elementReynoldsData,
        timeStep,
        bucketId);
    });
}

} // namespace mare
