/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SOLUTION_NORM_POST_PROCESSING_H
#define SOLUTION_NORM_POST_PROCESSING_H

#include "input/InputOptions.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Part.hpp>

#include <vector>

// Nodal error norms of each dof against its user function (exact solution)
// over the locally owned nodes of the target parts, on the device: with
// e = dof - exact and N nodes, sums and max over nodes and components,
//   Loo = max |e_c|,  L1 = sum |e_c| / N,  L2 = sqrt(sum e_c^2 / N).
// Fields <dof>_exact and <dof>_error, with the function's components, hold
// the exact solution and the error (output variables if requested). Rank 0
// writes one line per dof every output_frequency steps to the file.

namespace mare{

class Realm;

class SolutionNormPostProcessing
{
public:

  // Before populate: declare the exact and error fields on the parts.
  SolutionNormPostProcessing(
    Realm& realm,
    const SolutionNormOptions& options,
    const stk::mesh::PartVector& parts);

  // After populate: find the dof fields, write the file header and fill the
  // exact and error fields for the initial output.
  void initialize(const double startTime);

  // The norms, if the step is a multiple of the output frequency.
  void execute(const int step, const double time);

private:

  // The exact and error fields of every dof at the time.
  void compute_error(const double time);

  Realm& realm_;

  const SolutionNormOptions options_;

  const stk::mesh::PartVector parts_;

  struct DofNorm
  {
    std::string dofName;
    std::string functionName;
    stk::mesh::Field<double>* dof = nullptr;
    stk::mesh::Field<double>* exact = nullptr;
    stk::mesh::Field<double>* error = nullptr;
  };

  std::vector<DofNorm> norms_;
};

} // namespace mare

#endif
