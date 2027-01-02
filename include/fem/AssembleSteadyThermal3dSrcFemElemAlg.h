/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_STEADY_THERMAL3D_SRC_FEM_ELEM_ALG_H
#define ASSEMBLE_STEADY_THERMAL3D_SRC_FEM_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin form of the steady_3d_thermal manufactured-solution source, Int w S dV,
// explicit: rhs only.
class AssembleSteadyThermal3dSrcFemElemAlg
  : public TopologyDispatch<
      AssembleSteadyThermal3dSrcFemElemAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleSteadyThermal3dSrcFemElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates);

  ~AssembleSteadyThermal3dSrcFemElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;
};

} // namespace mare

#endif
