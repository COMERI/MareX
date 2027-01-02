/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef INPUT_OPTIONS_H
#define INPUT_OPTIONS_H

#include <limits>
#include <map>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

// The parsed input file. Plain data: the classes that build the simulation
// read these structs and never see YAML.

namespace mare{

// What a solve does with the preconditioner built by an earlier solve: use it
// unchanged, update it with the new matrix values on the kept structure, or
// build a new one.
enum class PreconditionerUpdate { Keep, Reuse, Recompute };

struct LinearSolverOptions
{
  std::string name;
  std::string method;          // Belos solver
  std::string preconditioner;  // Ifpack2 relaxation type, e.g. Jacobi, or MueLu
  bool useMueLu = false;
  std::string mueluXmlFile = "milestone.xml";
  PreconditionerUpdate preconditionerUpdate = PreconditionerUpdate::Keep;
  double tolerance = 1.0e-12;
  int maxIterations = 100;
  int kspace = 50;             // Krylov space size (GMRES restart)
  int outputLevel = 0;
};

struct EquationSystemOptions
{
  std::string type;            // HeatConduction or LowMachEOM
  std::string name;
  int maxIterations = 1;
  double convergenceTolerance = 1.0e-5;
  bool solveContinuity = true;  // LowMachEOM; false keeps the initial pressure
};

struct InitialConditionOptions
{
  std::string name;
  std::vector<std::string> targetNames;
  std::map<std::string, double> values;  // field name to constant value
  std::map<std::string, std::vector<double>> vectorValues;  // field name to components
  std::map<std::string, std::string> userFunctions;  // field name to user function name
};

struct MaterialPropertyOptions
{
  std::vector<std::string> targetNames;
  std::map<std::string, double> constants;  // property name to value
};

struct WallBoundaryConditionOptions
{
  std::string name;
  std::string type;            // adiabatic, temperature or convection, from the user data
  std::vector<std::string> targetNames;
  std::map<std::string, double> userData;
  std::map<std::string, std::string> userFunctions;  // dof to user function name
  std::vector<double> velocity;  // specified wall velocity; empty: no slip
};

struct OpenBoundaryConditionOptions
{
  std::string name;
  std::vector<std::string> targetNames;
  double pressure = 0.0;         // static, or total entering if requested
  bool useTotalPressure = false; // pressure is total where the flow enters
  std::vector<double> velocity;  // specified entrainment velocity
};

struct InflowBoundaryConditionOptions
{
  std::string name;
  std::vector<std::string> targetNames;
  std::vector<double> velocity;  // specified velocity; empty: the user function
  std::map<std::string, std::string> userFunctions;  // dof to user function name
};

struct SymmetryBoundaryConditionOptions
{
  std::string name;
  std::vector<std::string> targetNames;
};

struct OutputOptions
{
  std::string fileName;
  int frequency = 1;
  std::vector<std::string> variables;
};

struct SolutionNormOptions
{
  int outputFrequency = 1;
  std::string fileName = "norms.dat";
  int spacing = 12;
  int precision = 6;
  std::vector<std::string> targetNames;  // empty: no solution norm
  std::vector<std::pair<std::string, std::string>> dofUserFunctions;
};

// Adaptive time step of a realm; targetCourant 0 when not given.
struct TimeStepControlOptions
{
  double targetCourant = 0.0;
  double changeFactor = 0.0;  // largest growth or cut from step to step
};

struct RealmOptions
{
  std::string name;
  std::string meshFile;
  std::string equationSystemsName;
  int maxIterations = 1;
  std::map<std::string, std::string> solverSpecification;  // dof to solver
  std::vector<EquationSystemOptions> systems;
  std::vector<InitialConditionOptions> initialConditions;
  MaterialPropertyOptions materialProperties;
  std::map<std::string, std::vector<std::string>> pdeContributions;  // dof to terms
  std::map<std::string, std::vector<double>> sourceTermParameters;  // dof to parameters
  bool consistentMassPressureGradient = false;  // dpdx by a linear solve
  double temperaturePenaltyFactor = 4.0;  // weak wall temperature, factor k / L
  double velocityPenaltyFactor = 4.0;  // weak wall and inflow velocity, factor mu / L
  bool useFem = false;  // Galerkin FEM algorithms (Tet10)
  double openPenaltyFactor = 4.0;  // open pressure penalty, factor / L
  double divUStressScaling = 0.0;  // scales the explicit div(u) viscous stress
  std::vector<WallBoundaryConditionOptions> wallBoundaryConditions;
  std::vector<OpenBoundaryConditionOptions> openBoundaryConditions;
  std::vector<InflowBoundaryConditionOptions> inflowBoundaryConditions;
  std::vector<SymmetryBoundaryConditionOptions> symmetryBoundaryConditions;
  OutputOptions output;
  SolutionNormOptions solutionNorm;
  TimeStepControlOptions timeStepControl;
};

struct TimeIntegratorOptions
{
  std::string name;
  double startTime = 0.0;
  int startStepCount = 0;
  int numSteps = 0;
  double timeStep = 0.0;  // the first step when adaptive
  bool adaptive = false;
  double steadyStateNonlinearResidual = std::numeric_limits<double>::min();
  std::vector<std::string> realmNames;
};

struct SimulationOptions
{
  std::string name;
  std::vector<LinearSolverOptions> linearSolvers;
  std::vector<RealmOptions> realms;
  TimeIntegratorOptions timeIntegrator;
};

// Parse an input file or input text. Unknown keys, missing required keys and
// unsupported values throw std::runtime_error naming the key and its line.
SimulationOptions parse_input_file(const std::string& fileName);

SimulationOptions parse_input_string(const std::string& text);

// Print the options in input order, for the log.
void print_options(std::ostream& os, const SimulationOptions& options);

} // namespace mare

#endif
