/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "input/InputOptions.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Parses the heat conduction input and checks values, then checks that a
// misspelled key, an unsupported value and an undefined name are rejected.

namespace{

int failures = 0;

void check(const bool ok, const std::string& what)
{
  if (!ok) {
    std::cout << "FAILED: " << what << std::endl;
    ++failures;
  }
}

// The text must be rejected with a message containing expected.
void check_rejected(const std::string& text, const std::string& expected)
{
  try {
    mare::parse_input_string(text);
    check(false, "accepted input that should fail: " + expected);
  }
  catch (const std::runtime_error& e) {
    const std::string message = e.what();
    check(message.find(expected) != std::string::npos,
          "message '" + message + "' should contain '" + expected + "'");
  }
}

const std::string minimal = R"(
linear_solvers:
  - name: s
    type: tpetra
    method: gmres
    preconditioner: jacobi
realms:
  - name: r
    mesh: m.exo
    equation_systems:
      name: e
      solver_system_specification:
        temperature: s
      systems:
        - HeatConduction:
            name: hc
Time_Integrators:
  - StandardTimeIntegrator:
      name: ti
      termination_step_count: 1
      time_step: 1.0
      realms:
        - r
)";

// minimal with one line replaced.
std::string with(const std::string& from, const std::string& to)
{
  std::string text = minimal;
  text.replace(text.find(from), from.size(), to);
  return text;
}

} // namespace

int
main()
{
  const mare::SimulationOptions options =
    mare::parse_input_file(std::string(MARE_SOURCE_DIR) + "/tests/integrated/cvfemHC/cvfemHC.i");

  mare::print_options(std::cout, options);

  check(options.linearSolvers.size() == 1, "one linear solver");
  check(!options.linearSolvers[0].useMueLu
          && options.linearSolvers[0].preconditioner == "Jacobi"
          && options.linearSolvers[0].preconditionerUpdate
               == mare::PreconditionerUpdate::Reuse,
        "Ifpack2 name, reuse");
  check(options.linearSolvers[0].tolerance == 1.0e-5, "linear solver tolerance");
  check(options.linearSolvers[0].maxIterations == 50, "linear solver iterations");
  check(options.realms.size() == 1, "one realm");

  const mare::RealmOptions& realm = options.realms[0];
  check(realm.systems.size() == 1 && realm.systems[0].type == "HeatConduction",
        "heat conduction system");
  check(realm.materialProperties.constants.at("specific_heat") == 2.0,
        "specific heat");
  check(realm.wallBoundaryConditions.size() == 3, "three walls");
  check(realm.wallBoundaryConditions[0].type == "temperature", "penalty wall");
  check(realm.wallBoundaryConditions[1].type == "convection", "convection wall");
  check(realm.wallBoundaryConditions[2].type == "adiabatic", "adiabatic wall");
  check(realm.pdeContributions.at("temperature")
          == std::vector<std::string>{"time", "diffusion"},
        "temperature terms: time, diffusion");
  check(options.timeIntegrator.numSteps == 200, "200 steps");

  // The minimal input parses.
  mare::parse_input_string(minimal);

  check_rejected(with("method: gmres", "methd: gmres"), "unknown key 'methd'");
  check_rejected(with("method: gmres", "method: gmres\n    use_edges: no"),
                 "unknown key 'use_edges'");
  check_rejected(with("preconditioner: jacobi", "preconditioner: ilu"),
                 "preconditioner must be");
  check_rejected(with("temperature: s", "temperature: t"),
                 "linear solver 't'");
  check_rejected(with("        - r\n", "        - q\n"), "realm 'q'");
  check_rejected(with("type: tpetra", "type: epetra"), "not supported yet");
  check_rejected(with("mesh: m.exo", "mesh: m.exo\n    automatic_aura: yes"),
                 "not supported yet");
  check_rejected(with("time_step: 1.0",
                      "time_step: 1.0\n      time_stepping_type: variable"),
                 "time_stepping_type must be fixed or adaptive");
  check(mare::parse_input_string(
          with("time_step: 1.0", "time_step: 1.0\n      steady_state_nonlinear_residual: 1.0e-7"))
          .timeIntegrator.steadyStateNonlinearResidual == 1.0e-7, "steady-state residual");
  check_rejected(with("time_step: 1.0",
                      "time_step: 1.0\n      steady_state_nonlinear_residual: 0.0"),
                 "steady_state_nonlinear_residual must be positive");
  check_rejected(with("time_step: 1.0",
                      "time_step: 1.0\n      time_stepping_type: adaptive"),
                 "adaptive requires a realm with time_step_control");
  const std::string control =
    "mesh: m.exo\n    time_step_control:\n      target_courant: 1.0\n"
    "      time_step_change_factor: ";
  check_rejected(with("mesh: m.exo", control + "1.25"),
                 "requires a LowMachEOM system");
  check_rejected(with("mesh: m.exo", control + "1.0"),
                 "time_step_change_factor must be greater than 1");
  check_rejected(with("preconditioner: jacobi",
                      "preconditioner: jacobi\n    muelu_xml_file_name: m.xml"),
                 "'muelu_xml_file_name' requires preconditioner: muelu");
  check_rejected(with("preconditioner: jacobi",
                      "preconditioner: jacobi\n    preconditioner_update: hold"),
                 "preconditioner_update must be keep, reuse or recompute");

  check_rejected(with("- HeatConduction:", "- HeatConduction:\n            solve_continuity: no"),
                 "unknown key 'solve_continuity'");

  // Prescribed pressure: a user-function initial condition, continuity not
  // solved.
  const mare::SimulationOptions pipe =
    mare::parse_input_file(std::string(MARE_SOURCE_DIR) + "/tests/integrated/cvfemPipePrescribedPressure/cvfemPipePrescribedPressure.i");
  const mare::RealmOptions& pipeRealm = pipe.realms[0];
  check(!pipeRealm.systems[0].solveContinuity, "solve_continuity: no");
  check(pipeRealm.initialConditions.size() == 2
          && pipeRealm.initialConditions[1].userFunctions.at("pressure")
               == "poiseuille_pipe",
        "user-function initial pressure");

  // Preconditioner update: keep by default, for every preconditioner.
  const mare::SimulationOptions relaxation =
    mare::parse_input_string(minimal);
  check(!relaxation.linearSolvers[0].useMueLu
          && relaxation.linearSolvers[0].preconditioner == "Jacobi"
          && relaxation.linearSolvers[0].preconditionerUpdate
               == mare::PreconditionerUpdate::Keep,
        "Ifpack2 name, keep by default");
  const mare::SimulationOptions recompute = mare::parse_input_string(with(
    "preconditioner: jacobi",
    "preconditioner: jacobi\n    preconditioner_update: recompute"));
  check(recompute.linearSolvers[0].preconditionerUpdate
          == mare::PreconditionerUpdate::Recompute,
        "relaxation, recompute");

  // MueLu: XML file and reuse.
  const mare::SimulationOptions muelu = mare::parse_input_string(with(
    "preconditioner: jacobi",
    "preconditioner: muelu\n    muelu_xml_file_name: xml/muelu.xml\n"
    "    preconditioner_update: reuse"));
  const mare::LinearSolverOptions& mueluSolver = muelu.linearSolvers[0];
  check(mueluSolver.useMueLu && mueluSolver.preconditioner == "MueLu"
          && mueluSolver.mueluXmlFile == "xml/muelu.xml"
          && mueluSolver.preconditionerUpdate
               == mare::PreconditionerUpdate::Reuse,
        "MueLu options");

  // A wall with no wall_user_data, or an empty one, is adiabatic.
  const std::string walls =
    "      systems:\n"
    "        - HeatConduction:\n"
    "            name: hc\n"
    "    boundary_conditions:\n"
    "      - wall_boundary_condition: w1\n"
    "        target_name: s1\n"
    "      - wall_boundary_condition: w2\n"
    "        target_name: s2\n"
    "        wall_user_data: {}\n";
  const mare::SimulationOptions withWalls = mare::parse_input_string(
    with("      systems:\n        - HeatConduction:\n            name: hc\n",
         walls));
  check(withWalls.realms[0].wallBoundaryConditions.size() == 2
          && withWalls.realms[0].wallBoundaryConditions[0].type == "adiabatic"
          && withWalls.realms[0].wallBoundaryConditions[1].type == "adiabatic",
        "adiabatic walls");

  // PDE terms are read per dof; the terms themselves are checked by the
  // equation system.
  const std::string terms =
    "      systems:\n"
    "        - HeatConduction:\n"
    "            name: hc\n"
    "    solution_options:\n"
    "      name: so\n"
    "      options:\n"
    "        - pde_contributions:\n"
    "            temperature: [time, diffusion]\n";
  const mare::SimulationOptions withTerms = mare::parse_input_string(
    with("      systems:\n        - HeatConduction:\n            name: hc\n",
         terms));
  check(withTerms.realms[0].pdeContributions.at("temperature").size() == 2,
        "pde_contributions in a minimal input");
  check_rejected(
    with("      systems:\n        - HeatConduction:\n            name: hc\n",
         [&] {
           std::string bad = terms;
           bad.replace(bad.find("pde_contributions"), 17, "pde_contribution");
           return bad;
         }()),
    "unknown option 'pde_contribution'");

  // Penalty factors and the consistent mass matrix of the pressure gradient.
  const std::string noTerms =
    "      systems:\n        - HeatConduction:\n            name: hc\n";
  const auto withSolutionOption = [&](const std::string& line) {
    return with(noTerms, noTerms
      + "    solution_options:\n      name: so\n" + line);
  };
  check(withTerms.realms[0].temperaturePenaltyFactor == 4.0
          && withTerms.realms[0].velocityPenaltyFactor == 4.0
          && withTerms.realms[0].openPenaltyFactor == 4.0
          && !withTerms.realms[0].consistentMassPressureGradient,
        "default penalty factors, lumped pressure gradient");
  check(mare::parse_input_string(
          withSolutionOption("      velocity_penalty_factor: 4.0\n"
                             "      open_penalty_factor: 2.0\n"))
          .realms[0].openPenaltyFactor == 2.0,
        "open_penalty_factor");
  check(mare::parse_input_string(
          withSolutionOption("      temperature_penalty_factor: 2.0\n"))
          .realms[0].temperaturePenaltyFactor == 2.0,
        "temperature_penalty_factor");
  check(!withTerms.realms[0].useFem
          && mare::parse_input_string(withSolutionOption("      use_fem: yes\n"))
               .realms[0].useFem,
        "use_fem");
  check_rejected(withSolutionOption("      temperature_penalty_factor: 0.0\n"),
                 "temperature_penalty_factor must be positive");
  check_rejected(withSolutionOption("      open_penalty_factor: 0.0\n"),
                 "open_penalty_factor must be positive");
  check_rejected(withSolutionOption("      velocity_penalty_factor: -1.0\n"),
                 "velocity_penalty_factor must be positive");
  check_rejected(
    withSolutionOption("      options:\n"
                       "        - consistent_mass_matrix_png:\n"
                       "            pressure: yes\n"),
    "needs a linear solver for dpdx");

  // Manufactured solution: a wall temperature from a user function and the
  // solution norm.
  const mare::SimulationOptions mms =
    mare::parse_input_file(std::string(MARE_SOURCE_DIR) + "/tests/integrated/cvfemHCMMSConvergence/cvfemHCMMSConvergence.i");
  const mare::RealmOptions& mmsRealm = mms.realms[0];
  check(mmsRealm.wallBoundaryConditions.size() == 1
          && mmsRealm.wallBoundaryConditions[0].type == "temperature"
          && mmsRealm.wallBoundaryConditions[0].userFunctions.at("temperature")
               == "steady_3d_thermal"
          && mmsRealm.wallBoundaryConditions[0].userData.empty(),
        "user function wall temperature");
  check(mmsRealm.solutionNorm.targetNames == std::vector<std::string>{"block_1"}
          && mmsRealm.solutionNorm.dofUserFunctions.size() == 1
          && mmsRealm.solutionNorm.dofUserFunctions[0].first == "temperature"
          && mmsRealm.solutionNorm.dofUserFunctions[0].second == "steady_3d_thermal"
          && mmsRealm.solutionNorm.fileName == "cvfemHCMMSConvergence.dat"
          && mmsRealm.solutionNorm.precision == 15,
        "solution norm");

  const std::string userWall =
    "      systems:\n"
    "        - HeatConduction:\n"
    "            name: hc\n"
    "    boundary_conditions:\n"
    "      - wall_boundary_condition: w1\n"
    "        target_name: s1\n"
    "        wall_user_data:\n"
    "          user_function_name:\n"
    "            temperature: steady_3d_thermal\n";
  const std::string systems =
    "      systems:\n        - HeatConduction:\n            name: hc\n";
  mare::parse_input_string(with(systems, userWall));
  check_rejected(
    with(systems, [&] {
      std::string bad = userWall;
      bad.replace(bad.find("steady_3d_thermal"), 17, "steady_2d_thermal");
      return bad;
    }()),
    "unknown user function 'steady_2d_thermal'");
  check_rejected(
    with(systems, [&] {
      std::string bad = userWall;
      bad.replace(bad.find("temperature: steady_3d_thermal"), 11, "pressure");
      return bad;
    }()),
    "unknown user function 'steady_3d_thermal' for pressure");
  check_rejected(
    with(systems, userWall + "          temperature: 300.0\n"),
    "both as a value and as a user function");

  const std::string norm =
    "      systems:\n"
    "        - HeatConduction:\n"
    "            name: hc\n"
    "    solution_norm:\n"
    "      target_name: block_1\n"
    "      dof_user_function_pair:\n"
    "        - [temperature, steady_3d_thermal]\n";
  const mare::SimulationOptions withNorm =
    mare::parse_input_string(with(systems, norm));
  check(withNorm.realms[0].solutionNorm.outputFrequency == 1
          && withNorm.realms[0].solutionNorm.fileName == "norms.dat",
        "solution norm defaults");
  check_rejected(
    with(systems, [&] {
      std::string bad = norm;
      bad.replace(bad.find("[temperature, steady_3d_thermal]"), 32, "[temperature]");
      return bad;
    }()),
    "expected a pair");

  std::cout << (failures == 0 ? "PASS" : "FAIL") << std::endl;
  return failures == 0 ? 0 : 1;
}
