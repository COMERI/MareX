/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_STEADY_THERMAL_3D_SRC_SCV_ELEM_ALG_H
#define ASSEMBLE_STEADY_THERMAL_3D_SRC_SCV_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Assembles the source of the manufactured solution steady_3d_thermal
// (SteadyThermal3dSource, user_function/SteadyThermal3dFunction.h) into the
// rhs: at each SCV integration point, with the source S evaluated at the ip
// coordinates (interpolated from the nodes), rhs[n] += S V_s for each volume
// s it serves.
// The source does not depend on the temperature, so there is no lhs.
class AssembleSteadyThermal3dSrcScvElemAlg
  : public TopologyDispatch<AssembleSteadyThermal3dSrcScvElemAlg, SolverAlgorithm>
{
public:

  AssembleSteadyThermal3dSrcScvElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates);

  ~AssembleSteadyThermal3dSrcScvElemAlg() = default;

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
