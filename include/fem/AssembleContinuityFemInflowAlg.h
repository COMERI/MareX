/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONTINUITY_FEM_INFLOW_ALG_H
#define ASSEMBLE_CONTINUITY_FEM_INFLOW_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

struct TimeState;

// Galerkin continuity's specified mass flow divided by tau, 1/tau Int w rho u_j n_j dS
// (inflow, or blowing at a wall), explicit: rhs only.
class AssembleContinuityFemInflowAlg
  : public TopologyDispatch<
      AssembleContinuityFemInflowAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleContinuityFemInflowAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocityBc,
    const TimeState& timeState);

  ~AssembleContinuityFemInflowAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocityBc_;

  const TimeState& timeState_;
};

} // namespace mare

#endif
