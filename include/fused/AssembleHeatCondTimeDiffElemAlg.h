/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_HEAT_COND_TIME_DIFF_ELEM_ALG_H
#define ASSEMBLE_HEAT_COND_TIME_DIFF_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Assembles the heat conduction time term rho cp dT/dt (backward Euler, SCV)
// and diffusion -div(k grad T) (SCS) in one element pass, residual form: one
// gather and one sum_into per element. The per-ip physics are the helpers
// heat_cond_time_ip and scalar_diffusion_ip; the mass is consistent or lumped
// (shifted shape functions), chosen at construction.
class AssembleHeatCondTimeDiffElemAlg
  : public TopologyDispatch<AssembleHeatCondTimeDiffElemAlg, SolverAlgorithm>
{
public:

  AssembleHeatCondTimeDiffElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& specificHeat,
    stk::mesh::Field<double>& conductivity,
    stk::mesh::Field<double>& temperature,
    const TimeState& timeState,
    const bool lumpedMass);

  ~AssembleHeatCondTimeDiffElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& specificHeat_;

  stk::mesh::Field<double>& conductivity_;

  stk::mesh::Field<double>& temperatureNp1_;

  stk::mesh::Field<double>& temperatureN_;

  const TimeState& timeState_;

  const bool lumpedMass_;
};

} // namespace mare

#endif
