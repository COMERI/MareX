/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef LINEAR_SOLVER_H
#define LINEAR_SOLVER_H

#include "input/InputOptions.h"
#include "linear_system/LinearSystem.h"

#include <Ifpack2_Preconditioner.hpp>

#include <MueLu_TpetraOperator.hpp>

#include <Teuchos_RCP.hpp>

#include <Tpetra_Operator.hpp>

// Solves a LinearSystem's owned rows with a right-preconditioned Belos solver
// and an Ifpack2 relaxation or MueLu preconditioner. The first solve builds the
// preconditioner; later solves follow preconditionerUpdate: keep uses it
// unchanged, reuse updates it with the new matrix values on the kept structure
// (Ifpack2 compute(); MueLu aggregates and transfers), recompute builds a new
// one. Keep assumes the matrix connectivity and entries do not change; reuse,
// the connectivity.

namespace mare{

class LinearSolver
{
public:

  using Scalar = LinearSystem::Scalar;
  using LO = LinearSystem::LO;
  using GO = LinearSystem::GO;
  using Node = LinearSystem::Node;
  using MultiVector = LinearSystem::MultiVector;
  using Operator = Tpetra::Operator<Scalar, LO, GO, Node>;
  using MueLuOperator = MueLu::TpetraOperator<Scalar, LO, GO, Node>;
  using Relaxation = Ifpack2::Preconditioner<Scalar, LO, GO, Node>;

  explicit LinearSolver(const LinearSolverOptions& options);

  // Owned-row node coordinates, one column per dimension, handed to MueLu
  // (aggregation and repartitioning); set before the first solve.
  void set_coordinates(const Teuchos::RCP<MultiVector>& coordinates)
  {
    coordinates_ = coordinates;
  }

  // Solve A x = b of linsys after load_complete(). x is on owned_map(); it is
  // the initial guess on entry and the solution on exit. Returns true if
  // converged.
  bool solve(
    LinearSystem& linsys,
    MultiVector& x,
    int& numIterations);

  // The 2-norm of b - A x after the last solve.
  double linear_residual() const { return linearResidual_; }

private:

  // The preconditioner for this solve, built or updated as the options say.
  Teuchos::RCP<Operator> preconditioner(LinearSystem& linsys);

  Teuchos::RCP<Operator> relaxation(LinearSystem& linsys);

  Teuchos::RCP<Operator> muelu(LinearSystem& linsys);

  const LinearSolverOptions options_;

  double linearResidual_ = 0.0;

  Teuchos::RCP<MultiVector> coordinates_;

  Teuchos::RCP<Relaxation> relaxation_;

  Teuchos::RCP<MueLuOperator> muelu_;
};

} // namespace mare

#endif
