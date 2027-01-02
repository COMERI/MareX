/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PRESSURE_FEM_OPEN_ALG_H
#define ASSEMBLE_MOMENTUM_PRESSURE_FEM_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin pressure at an open boundary, Int w p_open n_i dS with p_open from
// open_pressure_bip, explicit: rhs only.
class AssembleMomentumPressureFemOpenAlg
  : public TopologyDispatch<
      AssembleMomentumPressureFemOpenAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleMomentumPressureFemOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocityLagged,
    stk::mesh::Field<double>& pressureBc,
    stk::mesh::Field<double>& totalPressureFactor);

  ~AssembleMomentumPressureFemOpenAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& pressureBc_;

  stk::mesh::Field<double>& totalPressureFactor_;
};

} // namespace mare

#endif
