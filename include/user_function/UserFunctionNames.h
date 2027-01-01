/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef USER_FUNCTION_NAMES_H
#define USER_FUNCTION_NAMES_H

#include <string>

namespace mare{

// True for a known user function (an exact solution) of a dof; the input
// parser and user_function/NodalUserFunction.cpp share this list of
// (dof, name) pairs.
inline bool is_user_function(const std::string& dofName, const std::string& functionName)
{
  return (dofName == "temperature" && functionName == "steady_3d_thermal")
    || (dofName == "velocity" && functionName == "poiseuille_pipe")
    || (dofName == "velocity" && functionName == "poiseuille_channel")
    || (dofName == "pressure" && functionName == "poiseuille_pipe");
}

} // namespace mare

#endif
