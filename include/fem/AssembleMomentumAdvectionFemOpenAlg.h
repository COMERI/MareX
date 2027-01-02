/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_ADVECTION_FEM_OPEN_ALG_H
#define ASSEMBLE_MOMENTUM_ADVECTION_FEM_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

struct TimeState;

// Galerkin advection of momentum through an open boundary, Int w mdot u_i dS, with
// continuity's open mass flux (its pressure stabilization and penalty included) of
// the lagged velocity and G p. Leaving, the boundary velocity is advected
// (implicit); entrained, the normal velocity mdot/(rho |A|) and the tangential part
// of the specified velocity.
class AssembleMomentumAdvectionFemOpenAlg
  : public TopologyDispatch<
      AssembleMomentumAdvectionFemOpenAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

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
    const double penaltyFactor);

  ~AssembleMomentumAdvectionFemOpenAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename FaceTraits, typename ElemTraits>
  void execute_face_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& openVelocityBc_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& pressureBc_;

  stk::mesh::Field<double>& totalPressureFactor_;

  stk::mesh::Field<double>& dpdxLagged_;

  const TimeState& timeState_;

  const double penaltyFactor_;
};

} // namespace mare

#endif
