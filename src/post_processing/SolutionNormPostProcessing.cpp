/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "post_processing/SolutionNormPostProcessing.h"

#include "env/MareXEnv.h"
#include "simulation/Realm.h"
#include "user_function/NodalUserFunction.h"

#include <stk_io/IossBridge.hpp>
#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/GetEntities.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_util/parallel/ParallelReduce.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace mare{

SolutionNormPostProcessing::SolutionNormPostProcessing(
  Realm& realm,
  const SolutionNormOptions& options,
  const stk::mesh::PartVector& parts)
  : realm_(realm),
    options_(options),
    parts_(parts)
{
  stk::mesh::MetaData& meta = realm_.meta();
  for (const auto& [dofName, functionName] : options_.dofUserFunctions) {
    DofNorm norm;
    norm.dofName = dofName;
    norm.functionName = functionName;
    norm.exact =
      &meta.declare_field<double>(stk::topology::NODE_RANK, dofName + "_exact");
    norm.error =
      &meta.declare_field<double>(stk::topology::NODE_RANK, dofName + "_error");
    const int numComponents = user_function_num_components(dofName, functionName);
    if (numComponents == 3) {
      stk::io::set_field_output_type(*norm.exact, stk::io::FieldOutputType::VECTOR_3D);
      stk::io::set_field_output_type(*norm.error, stk::io::FieldOutputType::VECTOR_3D);
    }
    for (stk::mesh::Part* part : parts_) {
      stk::mesh::put_field_on_mesh(*norm.exact, *part, numComponents, nullptr);
      stk::mesh::put_field_on_mesh(*norm.error, *part, numComponents, nullptr);
    }
    norms_.push_back(norm);
  }
}

void
SolutionNormPostProcessing::initialize(const double startTime)
{
  const stk::mesh::MetaData& meta = realm_.meta();
  for (DofNorm& norm : norms_) {
    norm.dof = meta.get_field<double>(stk::topology::NODE_RANK, norm.dofName);
    if (norm.dof == nullptr) {
      throw std::runtime_error(
        "solution_norm: no nodal field named " + norm.dofName);
    }
  }

  if (realm_.bulk().parallel_rank() == 0) {
    const int w = options_.spacing;
    std::ofstream file(options_.fileName);
    file << "MareX Norm Post Processing" << std::endl;
    file << "Field" << std::setw(w) << "Step" << std::setw(w) << "Time"
         << std::setw(w) << "Node Count" << std::setw(w) << "Loo"
         << std::setw(w) << "L1" << std::setw(w) << "L2" << std::endl;
  }

  compute_error(startTime);
}

void
SolutionNormPostProcessing::compute_error(const double time)
{
  // exact and error on the device: error = dof - exact.
  for (DofNorm& norm : norms_) {
    const stk::mesh::Selector onError =
      stk::mesh::selectUnion(parts_) & stk::mesh::selectField(*norm.dof);
    fill_nodal_user_function(
      norm.dofName, norm.functionName, realm_.bulk(), realm_.coordinates(),
      *norm.exact, onError, time);
    stk::mesh::field_copy<stk::ngp::DeviceSpace>(
      *norm.dof, *norm.error, onError, stk::ngp::ExecSpace());
    stk::mesh::field_axpy<stk::ngp::DeviceSpace>(
      -1.0, *norm.exact, *norm.error, onError);
  }
}

void
SolutionNormPostProcessing::execute(const int step, const double time)
{
  if (step % options_.outputFrequency != 0) {
    return;
  }

  compute_error(time);

  stk::mesh::BulkData& bulk = realm_.bulk();
  const stk::mesh::MetaData& meta = realm_.meta();
  const stk::mesh::Selector targets = stk::mesh::selectUnion(parts_);
  const stk::mesh::Selector owned = meta.locally_owned_part() & targets;

  // Node count over the owned nodes of the targets (host, mesh data only).
  const double localCount = static_cast<double>(
    stk::mesh::count_selected_entities(owned, bulk.buckets(stk::topology::NODE_RANK)));
  double count = 0.0;
  stk::all_reduce_sum(bulk.parallel(), &localCount, &count, 1);

  std::ostream& log = MareXEnv::self().marexOutputP0();

  for (DofNorm& norm : norms_) {
    // Device reductions, summed over ranks.
    double loo = 0.0;
    double l1 = 0.0;
    double l2 = 0.0;
    stk::mesh::field_amax<stk::ngp::DeviceSpace>(loo, *norm.error, owned);
    stk::mesh::field_asum<stk::ngp::DeviceSpace>(l1, *norm.error, owned);
    stk::mesh::field_nrm2<stk::ngp::DeviceSpace>(l2, *norm.error, owned);
    l1 /= count;
    l2 /= std::sqrt(count);

    if (bulk.parallel_rank() == 0) {
      const int w = options_.spacing;
      std::ofstream file(options_.fileName, std::ios_base::app);
      file << std::setprecision(options_.precision) << norm.dofName
           << std::setw(w) << step << std::setw(w) << time
           << std::setw(w) << count << std::setw(w) << loo
           << std::setw(w) << l1 << std::setw(w) << l2 << std::endl;
    }

    log << "Solution norm " << norm.dofName << " (" << norm.functionName
        << ") step " << step << ": nodes " << count << std::scientific
        << std::setprecision(6) << ", Loo " << loo << ", L1 " << l1
        << ", L2 " << l2 << std::endl;
  }
}

} // namespace mare
