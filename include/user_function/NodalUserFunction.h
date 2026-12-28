/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef NODAL_USER_FUNCTION_H
#define NODAL_USER_FUNCTION_H

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <string>

// Named user functions (exact solutions) evaluated at the nodes on the
// device, one per (dof, name) pair. Known pairs: (temperature,
// steady_3d_thermal), (velocity, poiseuille_pipe), (pressure,
// poiseuille_pipe).

namespace mare{

// field = the user function of dofName called functionName at the node
// coordinates and time, every component, for the selected nodes, on the
// device; throws for an unknown pair or a field whose size differs from the
// function's number of components.
void fill_nodal_user_function(
  const std::string& dofName,
  const std::string& functionName,
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& field,
  const stk::mesh::Selector& selector,
  const double time);

// True if the user function of dofName called functionName depends on time;
// throws for an unknown pair.
bool user_function_is_time_dependent(
  const std::string& dofName,
  const std::string& functionName);

// Number of components of the user function of dofName called functionName;
// throws for an unknown pair.
int user_function_num_components(
  const std::string& dofName,
  const std::string& functionName);

} // namespace mare

#endif
