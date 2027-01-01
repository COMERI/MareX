/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "linear_system/LinearSolver.h"

#include <BelosLinearProblem.hpp>
#include <BelosSolverFactory.hpp>
#include <BelosTpetraAdapter.hpp>

#include <Ifpack2_Factory.hpp>

#include <MueLu_CreateTpetraPreconditioner.hpp>

#include <Teuchos_Array.hpp>
#include <Teuchos_ParameterList.hpp>

#include <algorithm>
#include <cctype>
#include <string>

namespace mare{

LinearSolver::LinearSolver(const LinearSolverOptions& options)
  : options_(options)
{
}

Teuchos::RCP<LinearSolver::Operator>
LinearSolver::preconditioner(LinearSystem& linsys)
{
  return options_.useMueLu ? muelu(linsys) : relaxation(linsys);
}

Teuchos::RCP<LinearSolver::Operator>
LinearSolver::relaxation(LinearSystem& linsys)
{
  using RowMatrix = Tpetra::RowMatrix<Scalar, LO, GO, Node>;

  if (relaxation_.is_null()
      || options_.preconditionerUpdate == PreconditionerUpdate::Recompute) {
    // initialize() sets up the structure, compute() reads the matrix values.
    Teuchos::RCP<const RowMatrix> rowMatrix = linsys.matrix();
    relaxation_ = Ifpack2::Factory::create<RowMatrix>("RELAXATION", rowMatrix);
    Teuchos::ParameterList params;
    params.set("relaxation: type", options_.preconditioner);
    relaxation_->setParameters(params);
    relaxation_->initialize();
    relaxation_->compute();
  }
  else if (options_.preconditionerUpdate == PreconditionerUpdate::Reuse) {
    relaxation_->compute();
  }
  return relaxation_;
}

Teuchos::RCP<LinearSolver::Operator>
LinearSolver::muelu(LinearSystem& linsys)
{
  if (muelu_.is_null()
      || options_.preconditionerUpdate == PreconditionerUpdate::Recompute) {
    // Hierarchy from the XML file, with the coordinates as user data and the
    // dofs per node as the block size. Reuse keeps R and P unless the file
    // sets another reuse type.
    Teuchos::ParameterList params;
    params.set("xml parameter file", options_.mueluXmlFile);
    params.set("number of equations", linsys.num_dof());
    if (options_.preconditionerUpdate == PreconditionerUpdate::Reuse) {
      params.set("reuse: type", "RP");
    }
    if (!coordinates_.is_null()) {
      params.sublist("user data").set("Coordinates", coordinates_);
    }
    Teuchos::RCP<Operator> matrix = linsys.matrix();
    muelu_ = MueLu::CreateTpetraPreconditioner<Scalar, LO, GO, Node>(matrix, params);
  }
  else if (options_.preconditionerUpdate == PreconditionerUpdate::Reuse) {
    // Kept aggregates and transfers, recomputed with the new matrix values.
    Teuchos::RCP<Tpetra::CrsMatrix<Scalar, LO, GO, Node>> matrix =
      linsys.matrix();
    MueLu::ReuseTpetraPreconditioner(matrix, *muelu_);
  }
  return muelu_;
}

bool
LinearSolver::solve(
  LinearSystem& linsys,
  MultiVector& x,
  int& numIterations)
{
  // Right preconditioning, so the solver's residual is the true residual.
  Teuchos::RCP<Operator> precond = preconditioner(linsys);

  // The FE right-hand side is used as a plain MultiVector on the owned map.
  Teuchos::RCP<MultiVector> rhs = linsys.rhs();
  Teuchos::RCP<MultiVector> solution = Teuchos::rcpFromRef(x);

  Teuchos::RCP<Belos::LinearProblem<Scalar, MultiVector, Operator>> problem =
    Teuchos::rcp(new Belos::LinearProblem<Scalar, MultiVector, Operator>(
      linsys.matrix(), solution, rhs));

  problem->setRightPrec(precond);
  problem->setProblem();

  Teuchos::RCP<Teuchos::ParameterList> solverParams =
    Teuchos::rcp(new Teuchos::ParameterList);

  // Tolerance is on the residual relative to the initial residual (Belos default).
  solverParams->set("Convergence Tolerance", options_.tolerance);
  solverParams->set("Maximum Iterations", options_.maxIterations);
  // GMRES restart length; other solvers do not take it.
  std::string solverName = options_.method;
  std::transform(solverName.begin(), solverName.end(), solverName.begin(),
                 [](unsigned char c) { return std::toupper(c); });
  if (options_.kspace > 0 && solverName.find("GMRES") != std::string::npos) {
    solverParams->set("Num Blocks", options_.kspace);
  }
  // Errors and warnings only; the caller reports iterations.
  solverParams->set("Verbosity", Belos::Errors + Belos::Warnings);

  // Solver chosen by name.
  Belos::SolverFactory<Scalar, MultiVector, Operator> factory;

  Teuchos::RCP<Belos::SolverManager<Scalar, MultiVector, Operator>> solver =
    factory.create(options_.method, solverParams);

  solver->setProblem(problem);

  const Belos::ReturnType result = solver->solve();

  numIterations = solver->getNumIters();

  // The solver's residual is relative to the initial residual, b for x = 0.
  Teuchos::Array<double> rhsNorm(1);
  rhs->norm2(rhsNorm());
  linearResidual_ = solver->achievedTol() * rhsNorm[0];

  return result == Belos::Converged;
}

} // namespace mare
