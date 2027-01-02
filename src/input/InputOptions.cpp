/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "input/InputOptions.h"

#include "user_function/UserFunctionNames.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <set>
#include <stdexcept>

namespace mare{
namespace{

// Line of a node in the input, counted from 1.
std::string line_of(const YAML::Node& node)
{
  return "line " + std::to_string(node.Mark().line + 1);
}

[[noreturn]] void input_error(
  const YAML::Node& node,
  const std::string& where,
  const std::string& message)
{
  throw std::runtime_error(
    "input error in " + where + " (" + line_of(node) + "): " + message);
}

// The node must be a map whose keys are all in allowed.
void check_keys(
  const YAML::Node& node,
  const std::string& where,
  const std::set<std::string>& allowed)
{
  if (!node.IsMap()) {
    input_error(node, where, "expected a map");
  }
  for (const auto& entry : node) {
    const std::string key = entry.first.as<std::string>();
    if (allowed.count(key) == 0) {
      input_error(entry.first, where, "unknown key '" + key + "'");
    }
  }
}

template <typename T>
T required(
  const YAML::Node& node,
  const std::string& key,
  const std::string& where)
{
  if (!node[key]) {
    input_error(node, where, "missing key '" + key + "'");
  }
  try {
    return node[key].as<T>();
  }
  catch (const YAML::Exception&) {
    input_error(node[key], where, "bad value for '" + key + "'");
  }
}

template <typename T>
T optional(
  const YAML::Node& node,
  const std::string& key,
  const T& fallback,
  const std::string& where)
{
  return node[key] ? required<T>(node, key, where) : fallback;
}

// An accepted key whose only supported value is expected.
template <typename T>
void require_value(
  const YAML::Node& node,
  const std::string& key,
  const T& expected,
  const std::string& where)
{
  if (node[key] && required<T>(node, key, where) != expected) {
    input_error(node[key], where,
                "'" + key + "' has a value that is not supported yet");
  }
}

// A target name is one part or a list of parts.
std::vector<std::string> target_names(
  const YAML::Node& node,
  const std::string& where)
{
  const YAML::Node target = node["target_name"];
  if (!target) {
    input_error(node, where, "missing key 'target_name'");
  }
  if (target.IsSequence()) {
    return target.as<std::vector<std::string>>();
  }
  return {target.as<std::string>()};
}

// A list entry that is a map with a single key, e.g. "- HeatConduction: {...}".
std::pair<std::string, YAML::Node> single_entry(
  const YAML::Node& node,
  const std::string& where)
{
  if (!node.IsMap() || node.size() != 1) {
    input_error(node, where, "expected a single-key entry");
  }
  const auto entry = node.begin();
  return {entry->first.as<std::string>(), entry->second};
}

// A user function must be known for its dof.
void check_user_function(
  const YAML::Node& node,
  const std::string& dofName,
  const std::string& functionName,
  const std::string& where)
{
  if (!is_user_function(dofName, functionName)) {
    input_error(node, where,
                "unknown user function '" + functionName + "' for " + dofName);
  }
}

// A map of dof names to user function names.
std::map<std::string, std::string> user_functions(
  const YAML::Node& node,
  const std::string& where)
{
  if (!node.IsMap()) {
    input_error(node, where, "user_function_name expects a map of dof to function");
  }
  std::map<std::string, std::string> functions;
  for (const auto& entry : node) {
    const std::string dof = entry.first.as<std::string>();
    const std::string name = entry.second.as<std::string>();
    check_user_function(entry.second, dof, name, where);
    functions[dof] = name;
  }
  return functions;
}

// A velocity: a list of three numbers.
std::vector<double> velocity(
  const YAML::Node& node,
  const std::string& where)
{
  std::vector<double> values;
  try {
    values = node.as<std::vector<double>>();
  }
  catch (const YAML::Exception&) {
    input_error(node, where, "velocity expects a list of numbers");
  }
  if (values.size() != 3) {
    input_error(node, where, "velocity expects three components");
  }
  return values;
}

LinearSolverOptions parse_linear_solver(const YAML::Node& node)
{
  const std::string where = "linear_solvers";
  check_keys(node, where,
             {"name", "type", "method", "preconditioner", "tolerance",
              "max_iterations", "kspace", "output_level",
              "muelu_xml_file_name", "preconditioner_update"});
  require_value<std::string>(node, "type", "tpetra", where);

  LinearSolverOptions options;
  options.name = required<std::string>(node, "name", where);
  options.method = required<std::string>(node, "method", where);
  // Input names to Ifpack2 relaxation types.
  const std::map<std::string, std::string> relaxation = {
    {"jacobi", "Jacobi"},
    {"gauss_seidel", "Gauss-Seidel"},
    {"symmetric_gauss_seidel", "Symmetric Gauss-Seidel"}};
  const std::string preconditioner =
    required<std::string>(node, "preconditioner", where);
  if (preconditioner == "muelu") {
    options.preconditioner = "MueLu";
    options.useMueLu = true;
    options.mueluXmlFile =
      optional(node, "muelu_xml_file_name", options.mueluXmlFile, where);
  }
  else {
    const auto it = relaxation.find(preconditioner);
    if (it == relaxation.end()) {
      input_error(node["preconditioner"], where,
                  "preconditioner must be jacobi, gauss_seidel, "
                  "symmetric_gauss_seidel or muelu");
    }
    options.preconditioner = it->second;
    if (node["muelu_xml_file_name"]) {
      input_error(node["muelu_xml_file_name"], where,
                  "'muelu_xml_file_name' requires preconditioner: muelu");
    }
  }
  const std::map<std::string, PreconditionerUpdate> update = {
    {"keep", PreconditionerUpdate::Keep},
    {"reuse", PreconditionerUpdate::Reuse},
    {"recompute", PreconditionerUpdate::Recompute}};
  if (node["preconditioner_update"]) {
    const auto u =
      update.find(required<std::string>(node, "preconditioner_update", where));
    if (u == update.end()) {
      input_error(node["preconditioner_update"], where,
                  "preconditioner_update must be keep, reuse or recompute");
    }
    options.preconditionerUpdate = u->second;
  }
  options.tolerance = optional(node, "tolerance", options.tolerance, where);
  options.maxIterations =
    optional(node, "max_iterations", options.maxIterations, where);
  options.kspace = optional(node, "kspace", options.kspace, where);
  options.outputLevel = optional(node, "output_level", options.outputLevel, where);
  return options;
}

void parse_equation_systems(const YAML::Node& node, RealmOptions& realm)
{
  const std::string where = "equation_systems";
  check_keys(node, where,
             {"name", "max_iterations", "solver_system_specification",
              "systems"});

  realm.equationSystemsName = required<std::string>(node, "name", where);
  realm.maxIterations =
    optional(node, "max_iterations", realm.maxIterations, where);
  realm.solverSpecification =
    required<std::map<std::string, std::string>>(
      node, "solver_system_specification", where);

  const YAML::Node systems = node["systems"];
  if (!systems || !systems.IsSequence()) {
    input_error(node, where, "missing list 'systems'");
  }
  for (const YAML::Node& entry : systems) {
    const auto [type, body] = single_entry(entry, "systems");
    if (type != "HeatConduction" && type != "LowMachEOM") {
      input_error(entry, "systems", "unknown equation system '" + type + "'");
    }
    if (type == "LowMachEOM") {
      check_keys(body, type, {"name", "max_iterations", "convergence_tolerance",
                              "solve_continuity"});
    }
    else {
      check_keys(body, type, {"name", "max_iterations", "convergence_tolerance"});
    }

    EquationSystemOptions system;
    system.type = type;
    system.name = required<std::string>(body, "name", type);
    system.maxIterations =
      optional(body, "max_iterations", system.maxIterations, type);
    system.convergenceTolerance =
      optional(body, "convergence_tolerance", system.convergenceTolerance, type);
    system.solveContinuity =
      optional(body, "solve_continuity", system.solveContinuity, type);
    realm.systems.push_back(system);
  }
}

// The first key gives the kind: constant values, or user functions.
InitialConditionOptions parse_initial_condition(const YAML::Node& node)
{
  const std::string where = "initial_conditions";
  InitialConditionOptions options;

  if (node["user_function"]) {
    check_keys(node, where, {"user_function", "target_name", "user_function_name"});
    options.name = required<std::string>(node, "user_function", where);
    options.targetNames = target_names(node, where);
    if (!node["user_function_name"]) {
      input_error(node, where, "missing required key 'user_function_name'");
    }
    options.userFunctions = user_functions(node["user_function_name"], where);
    return options;
  }

  check_keys(node, where, {"constant", "target_name", "value"});
  options.name = required<std::string>(node, "constant", where);
  options.targetNames = target_names(node, where);
  // A number for a scalar field, a list of numbers for a vector field.
  const YAML::Node values = node["value"];
  if (!values.IsMap()) {
    input_error(values, where, "expected a map of names to values");
  }
  for (const auto& entry : values) {
    const std::string field = entry.first.as<std::string>();
    try {
      if (entry.second.IsSequence()) {
        options.vectorValues[field] = entry.second.as<std::vector<double>>();
      }
      else {
        options.values[field] = entry.second.as<double>();
      }
    }
    catch (const YAML::Exception&) {
      input_error(entry.second, where, "expected a number or a list of numbers");
    }
  }
  return options;
}

MaterialPropertyOptions parse_material_properties(const YAML::Node& node)
{
  const std::string where = "material_properties";
  check_keys(node, where, {"target_name", "specifications"});

  MaterialPropertyOptions options;
  options.targetNames = target_names(node, where);
  for (const YAML::Node& spec : node["specifications"]) {
    check_keys(spec, where, {"name", "type", "value"});
    require_value<std::string>(spec, "type", "constant", where);
    options.constants[required<std::string>(spec, "name", where)] =
      required<double>(spec, "value", where);
  }
  return options;
}

void parse_solution_options(const YAML::Node& node, RealmOptions& realm)
{
  const std::string where = "solution_options";
  check_keys(node, where, {"name", "use_fem", "divU_stress_scaling",
                           "temperature_penalty_factor",
                           "velocity_penalty_factor", "open_penalty_factor",
                           "options"});

  realm.useFem = optional(node, "use_fem", realm.useFem, where);
  realm.divUStressScaling =
    optional(node, "divU_stress_scaling", realm.divUStressScaling, where);

  const auto penalty_factor = [&](const std::string& key, double& factor) {
    factor = optional(node, key, factor, where);
    if (factor <= 0.0) {
      input_error(node[key], where, key + " must be positive");
    }
  };
  penalty_factor("temperature_penalty_factor", realm.temperaturePenaltyFactor);
  penalty_factor("velocity_penalty_factor", realm.velocityPenaltyFactor);
  penalty_factor("open_penalty_factor", realm.openPenaltyFactor);

  for (const YAML::Node& entry : node["options"]) {
    const auto [option, body] = single_entry(entry, where);
    if (option == "pde_contributions") {
      realm.pdeContributions =
        body.as<std::map<std::string, std::vector<std::string>>>();
    }
    else if (option == "source_term_parameters") {
      realm.sourceTermParameters =
        body.as<std::map<std::string, std::vector<double>>>();
    }
    else if (option == "consistent_mass_matrix_png") {
      check_keys(body, option, {"pressure"});
      realm.consistentMassPressureGradient =
        required<bool>(body, "pressure", option);
    }
    else {
      input_error(entry, where, "unknown option '" + option + "'");
    }
  }
}

// The value of wall_boundary_condition is only a name; the type follows from
// the user data.
WallBoundaryConditionOptions parse_wall_bc(const YAML::Node& node)
{
  const std::string where = "boundary_conditions";
  check_keys(node, where,
             {"wall_boundary_condition", "target_name", "wall_user_data"});

  WallBoundaryConditionOptions options;
  options.name = required<std::string>(node, "wall_boundary_condition", where);
  options.targetNames = target_names(node, where);
  // No wall_user_data, or an empty one, is an adiabatic wall; user_function_name
  // maps a dof to a user function, every other key is a number.
  const YAML::Node data = node["wall_user_data"];
  if (data && data.size() > 0) {
    if (!data.IsMap()) {
      input_error(data, where, "expected a map of names to values");
    }
    for (const auto& entry : data) {
      const std::string key = entry.first.as<std::string>();
      if (key == "user_function_name") {
        options.userFunctions = user_functions(entry.second, where);
      }
      else if (key == "velocity") {
        options.velocity = velocity(entry.second, where);
      }
      else {
        try {
          options.userData[key] = entry.second.as<double>();
        }
        catch (const YAML::Exception&) {
          input_error(entry.second, where, "expected a number");
        }
      }
    }
  }

  // A temperature is either a number or a user function.
  if (options.userData.count("temperature") && options.userFunctions.count("temperature")) {
    input_error(data, where, "temperature is given both as a value and as a user function");
  }

  const std::set<std::string> keys = [&] {
    std::set<std::string> k;
    for (const auto& entry : options.userData) {
      k.insert(entry.first);
    }
    for (const auto& entry : options.userFunctions) {
      k.insert(entry.first);
    }
    return k;
  }();

  if (keys.empty()) {
    options.type = "adiabatic";
  }
  else if (keys == std::set<std::string>{"temperature"}) {
    options.type = "temperature";
  }
  else if (keys == std::set<std::string>{"heat_transfer_coefficient",
                                         "reference_temperature"}) {
    options.type = "convection";
  }
  else {
    input_error(node["wall_user_data"], where,
                "wall_user_data must be empty (adiabatic), 'temperature' (a value "
                "or user_function_name), or 'heat_transfer_coefficient' and "
                "'reference_temperature'");
  }
  return options;
}

// The value of open_boundary_condition is only a name; pressure is static,
// or total where the flow enters with use_total_pressure: yes.
OpenBoundaryConditionOptions parse_open_bc(const YAML::Node& node)
{
  const std::string where = "boundary_conditions";
  check_keys(node, where,
             {"open_boundary_condition", "target_name", "open_user_data"});

  OpenBoundaryConditionOptions options;
  options.name = required<std::string>(node, "open_boundary_condition", where);
  options.targetNames = target_names(node, where);

  const YAML::Node data = node["open_user_data"];
  if (data && data.size() > 0) {
    check_keys(data, where, {"pressure", "use_total_pressure", "velocity"});
    options.pressure = optional(data, "pressure", options.pressure, where);
    options.useTotalPressure = optional(
      data, "use_total_pressure", options.useTotalPressure, where);
    if (data["velocity"]) {
      options.velocity = velocity(data["velocity"], where);
    }
  }
  return options;
}

// The value of inflow_boundary_condition is only a name; the velocity is
// either three values or a user function.
InflowBoundaryConditionOptions parse_inflow_bc(const YAML::Node& node)
{
  const std::string where = "boundary_conditions";
  check_keys(node, where,
             {"inflow_boundary_condition", "target_name", "inflow_user_data"});

  InflowBoundaryConditionOptions options;
  options.name = required<std::string>(node, "inflow_boundary_condition", where);
  options.targetNames = target_names(node, where);

  const YAML::Node data = node["inflow_user_data"];
  if (!data) {
    input_error(node, where, "missing key 'inflow_user_data'");
  }
  check_keys(data, where, {"velocity", "user_function_name"});
  if (data["velocity"]) {
    options.velocity = velocity(data["velocity"], where);
  }
  if (data["user_function_name"]) {
    options.userFunctions = user_functions(data["user_function_name"], where);
    for (const auto& entry : options.userFunctions) {
      if (entry.first != "velocity") {
        input_error(data["user_function_name"], where,
                    "an inflow takes a user function for velocity only");
      }
    }
  }
  if (options.velocity.empty() == options.userFunctions.empty()) {
    input_error(data, where,
                "an inflow needs velocity, either a value or a user function");
  }
  return options;
}

// The value of symmetry_boundary_condition is only a name; it takes no data.
SymmetryBoundaryConditionOptions parse_symmetry_bc(const YAML::Node& node)
{
  const std::string where = "boundary_conditions";
  check_keys(node, where,
             {"symmetry_boundary_condition", "target_name", "symmetry_user_data"});

  SymmetryBoundaryConditionOptions options;
  options.name = required<std::string>(node, "symmetry_boundary_condition", where);
  options.targetNames = target_names(node, where);

  const YAML::Node data = node["symmetry_user_data"];
  if (data && data.size() > 0) {
    input_error(data, where, "symmetry_user_data must be empty");
  }
  return options;
}

OutputOptions parse_output(const YAML::Node& node)
{
  const std::string where = "output";
  check_keys(node, where,
             {"output_data_base_name", "output_frequency", "output_node_set",
              "output_variables"});
  require_value(node, "output_node_set", false, where);

  OutputOptions options;
  options.fileName = required<std::string>(node, "output_data_base_name", where);
  options.frequency = optional(node, "output_frequency", options.frequency, where);
  options.variables =
    required<std::vector<std::string>>(node, "output_variables", where);
  return options;
}

// Nodal norms of the difference between a dof and a user function.
SolutionNormOptions parse_solution_norm(const YAML::Node& node)
{
  const std::string where = "solution_norm";
  check_keys(node, where,
             {"output_frequency", "file_name", "spacing", "precision",
              "percision", "target_name", "dof_user_function_pair"});

  SolutionNormOptions options;
  options.outputFrequency =
    optional(node, "output_frequency", options.outputFrequency, where);
  options.fileName = optional(node, "file_name", options.fileName, where);
  options.spacing = optional(node, "spacing", options.spacing, where);
  options.precision = optional(node, "percision", options.precision, where);
  options.precision = optional(node, "precision", options.precision, where);
  options.targetNames = target_names(node, where);

  const YAML::Node pairs = node["dof_user_function_pair"];
  if (!pairs || !pairs.IsSequence() || pairs.size() == 0) {
    input_error(node, where, "missing list 'dof_user_function_pair'");
  }
  for (const YAML::Node& pair : pairs) {
    if (!pair.IsSequence() || pair.size() != 2) {
      input_error(pair, where, "expected a pair [dof, user function]");
    }
    const std::string dof = pair[0].as<std::string>();
    const std::string name = pair[1].as<std::string>();
    check_user_function(pair[1], dof, name, where);
    options.dofUserFunctions.emplace_back(dof, name);
  }
  if (options.outputFrequency < 1) {
    input_error(node["output_frequency"], where, "output_frequency must be positive");
  }
  return options;
}

TimeStepControlOptions parse_time_step_control(const YAML::Node& node)
{
  const std::string where = "time_step_control";
  check_keys(node, where, {"target_courant", "time_step_change_factor"});

  TimeStepControlOptions options;
  options.targetCourant = required<double>(node, "target_courant", where);
  options.changeFactor =
    required<double>(node, "time_step_change_factor", where);
  if (!(options.targetCourant > 0.0)) {
    input_error(node["target_courant"], where,
                "target_courant must be positive");
  }
  if (!(options.changeFactor > 1.0)) {
    input_error(node["time_step_change_factor"], where,
                "time_step_change_factor must be greater than 1");
  }
  return options;
}

RealmOptions parse_realm(const YAML::Node& node)
{
  const std::string where = "realms";
  check_keys(node, where,
             {"name", "mesh", "use_edges", "automatic_aura", "equation_systems",
              "initial_conditions", "material_properties", "solution_options",
              "boundary_conditions", "output", "solution_norm",
              "time_step_control"});
  require_value(node, "use_edges", false, where);
  require_value(node, "automatic_aura", false, where);

  RealmOptions realm;
  realm.name = required<std::string>(node, "name", where);
  realm.meshFile = required<std::string>(node, "mesh", where);

  if (!node["equation_systems"]) {
    input_error(node, where, "missing key 'equation_systems'");
  }
  parse_equation_systems(node["equation_systems"], realm);

  for (const YAML::Node& ic : node["initial_conditions"]) {
    realm.initialConditions.push_back(parse_initial_condition(ic));
  }
  if (node["material_properties"]) {
    realm.materialProperties =
      parse_material_properties(node["material_properties"]);
  }
  if (node["solution_options"]) {
    parse_solution_options(node["solution_options"], realm);
  }
  if (realm.consistentMassPressureGradient
      && realm.solverSpecification.count("dpdx") == 0) {
    input_error(node["solution_options"], where,
                "consistent_mass_matrix_png for pressure needs a linear solver"
                " for dpdx in solver_system_specification");
  }
  for (const YAML::Node& bc : node["boundary_conditions"]) {
    if (bc["open_boundary_condition"]) {
      realm.openBoundaryConditions.push_back(parse_open_bc(bc));
    }
    else if (bc["inflow_boundary_condition"]) {
      realm.inflowBoundaryConditions.push_back(parse_inflow_bc(bc));
    }
    else if (bc["symmetry_boundary_condition"]) {
      realm.symmetryBoundaryConditions.push_back(parse_symmetry_bc(bc));
    }
    else {
      realm.wallBoundaryConditions.push_back(parse_wall_bc(bc));
    }
  }
  if (node["output"]) {
    realm.output = parse_output(node["output"]);
  }
  if (node["solution_norm"]) {
    realm.solutionNorm = parse_solution_norm(node["solution_norm"]);
  }
  if (node["time_step_control"]) {
    realm.timeStepControl = parse_time_step_control(node["time_step_control"]);
    const bool hasCourant =
      std::any_of(realm.systems.begin(), realm.systems.end(),
                  [](const EquationSystemOptions& s) { return s.type == "LowMachEOM"; });
    if (!hasCourant) {
      input_error(node["time_step_control"], where,
                  "time_step_control requires a LowMachEOM system");
    }
  }
  return realm;
}

TimeIntegratorOptions parse_time_integrators(const YAML::Node& node)
{
  const std::string where = "Time_Integrators";
  if (!node.IsSequence() || node.size() != 1) {
    input_error(node, where, "expected one time integrator");
  }
  const auto [type, body] = single_entry(node[0], where);
  if (type != "StandardTimeIntegrator") {
    input_error(node[0], where, "unknown time integrator '" + type + "'");
  }
  check_keys(body, type,
             {"name", "start_time", "termination_step_count", "time_step",
              "time_stepping_type", "time_step_count", "second_order_accuracy",
              "steady_state_nonlinear_residual", "realms"});
  require_value(body, "second_order_accuracy", false, type);

  TimeIntegratorOptions options;
  options.name = required<std::string>(body, "name", type);
  options.startTime = optional(body, "start_time", options.startTime, type);
  options.startStepCount =
    optional(body, "time_step_count", options.startStepCount, type);
  options.numSteps = required<int>(body, "termination_step_count", type);
  options.timeStep = required<double>(body, "time_step", type);
  const std::string stepping =
    optional<std::string>(body, "time_stepping_type", "fixed", type);
  if (stepping != "fixed" && stepping != "adaptive") {
    input_error(body["time_stepping_type"], type,
                "time_stepping_type must be fixed or adaptive");
  }
  options.adaptive = stepping == "adaptive";
  options.steadyStateNonlinearResidual =
    optional(body, "steady_state_nonlinear_residual",
             options.steadyStateNonlinearResidual, type);
  if (!(options.steadyStateNonlinearResidual > 0.0)) {
    input_error(body["steady_state_nonlinear_residual"], type,
                "steady_state_nonlinear_residual must be positive");
  }
  options.realmNames = required<std::vector<std::string>>(body, "realms", type);
  return options;
}

SimulationOptions parse_root(const YAML::Node& root)
{
  const std::string where = "the input file";
  check_keys(root, where,
             {"Simulation", "linear_solvers", "realms", "Time_Integrators"});

  SimulationOptions options;

  const YAML::Node simulation = root["Simulation"];
  if (simulation) {
    check_keys(simulation, "Simulation", {"name"});
    options.name = required<std::string>(simulation, "name", "Simulation");
  }

  for (const YAML::Node& solver : root["linear_solvers"]) {
    options.linearSolvers.push_back(parse_linear_solver(solver));
  }

  if (!root["realms"] || !root["realms"].IsSequence()) {
    input_error(root, where, "missing list 'realms'");
  }
  for (const YAML::Node& realm : root["realms"]) {
    options.realms.push_back(parse_realm(realm));
  }

  if (!root["Time_Integrators"]) {
    input_error(root, where, "missing key 'Time_Integrators'");
  }
  options.timeIntegrator = parse_time_integrators(root["Time_Integrators"]);

  // Names that refer to other entries must exist.
  for (const RealmOptions& realm : options.realms) {
    for (const auto& [dof, solverName] : realm.solverSpecification) {
      const bool found =
        std::any_of(options.linearSolvers.begin(), options.linearSolvers.end(),
                    [&](const LinearSolverOptions& s) { return s.name == solverName; });
      if (!found) {
        throw std::runtime_error(
          "input error: realm " + realm.name + " asks for linear solver '"
          + solverName + "' for " + dof + ", which is not defined");
      }
    }
  }
  for (const std::string& realmName : options.timeIntegrator.realmNames) {
    const bool found =
      std::any_of(options.realms.begin(), options.realms.end(),
                  [&](const RealmOptions& r) { return r.name == realmName; });
    if (!found) {
      throw std::runtime_error(
        "input error: the time integrator names realm '" + realmName
        + "', which is not defined");
    }
  }

  // An adaptive step needs a target from a realm; a fixed step uses none.
  const bool hasControl =
    std::any_of(options.realms.begin(), options.realms.end(),
                [](const RealmOptions& r) { return r.timeStepControl.targetCourant > 0.0; });
  if (options.timeIntegrator.adaptive != hasControl) {
    throw std::runtime_error(
      options.timeIntegrator.adaptive
        ? "input error: time_stepping_type: adaptive requires a realm with"
          " time_step_control"
        : "input error: time_step_control requires time_stepping_type:"
          " adaptive");
  }

  return options;
}

void print_names(std::ostream& os, const std::vector<std::string>& names)
{
  for (std::size_t k = 0; k < names.size(); ++k) {
    os << (k == 0 ? "" : ", ") << names[k];
  }
}

void print_numbers(std::ostream& os, const std::map<std::string, double>& values)
{
  bool first = true;
  for (const auto& [name, value] : values) {
    os << (first ? "" : ", ") << name << " = " << value;
    first = false;
  }
}

void print_vector(std::ostream& os, const std::vector<double>& values)
{
  os << "[";
  for (std::size_t k = 0; k < values.size(); ++k) {
    os << (k == 0 ? "" : ", ") << values[k];
  }
  os << "]";
}

} // namespace

SimulationOptions parse_input_file(const std::string& fileName)
{
  YAML::Node root;
  try {
    root = YAML::LoadFile(fileName);
  }
  catch (const YAML::Exception& e) {
    throw std::runtime_error(
      "input error: cannot read " + fileName + ": " + e.what());
  }
  return parse_root(root);
}

SimulationOptions parse_input_string(const std::string& text)
{
  return parse_root(YAML::Load(text));
}

void print_options(std::ostream& os, const SimulationOptions& options)
{
  os << "Simulation: " << options.name << "\n";

  for (const LinearSolverOptions& s : options.linearSolvers) {
    os << "  linear solver " << s.name << ": " << s.method << " + "
       << s.preconditioner << ", tolerance " << s.tolerance
       << ", max iterations " << s.maxIterations << ", kspace " << s.kspace
       << ", preconditioner update "
       << (s.preconditionerUpdate == PreconditionerUpdate::Keep ? "keep"
           : s.preconditionerUpdate == PreconditionerUpdate::Reuse ? "reuse"
           : "recompute");
    if (s.useMueLu) {
      os << ", xml " << s.mueluXmlFile;
    }
    os << "\n";
  }

  for (const RealmOptions& r : options.realms) {
    os << "  realm " << r.name << ": mesh " << r.meshFile << "\n";
    os << "    equation systems " << r.equationSystemsName
       << ", nonlinear iterations " << r.maxIterations << "\n";
    for (const EquationSystemOptions& e : r.systems) {
      os << "      " << e.type << " " << e.name << ": max iterations "
         << e.maxIterations << ", tolerance " << e.convergenceTolerance
         << (e.solveContinuity ? "" : ", continuity not solved: initial pressure kept")
         << "\n";
    }
    for (const auto& [dof, solver] : r.solverSpecification) {
      os << "      " << dof << " solved with " << solver << "\n";
    }
    for (const auto& [dof, terms] : r.pdeContributions) {
      os << "      " << dof << " terms: ";
      print_names(os, terms);
      os << "\n";
    }
    for (const auto& [dof, parameters] : r.sourceTermParameters) {
      os << "      " << dof << " source term parameters ";
      print_vector(os, parameters);
      os << "\n";
    }
    os << "      projected pressure gradient mass matrix "
       << (r.consistentMassPressureGradient ? "consistent" : "lumped") << "\n";
    os << "      temperature penalty factor " << r.temperaturePenaltyFactor << "\n";
    os << "      velocity penalty factor " << r.velocityPenaltyFactor << "\n";
    os << "      algorithms " << (r.useFem ? "Galerkin FEM" : "CVFEM") << "\n";
    os << "      open penalty factor " << r.openPenaltyFactor << "\n";
    os << "      div(u) stress scaling " << r.divUStressScaling << "\n";
    for (const InitialConditionOptions& ic : r.initialConditions) {
      os << "    initial condition " << ic.name << " on ";
      print_names(os, ic.targetNames);
      os << ": ";
      print_numbers(os, ic.values);
      for (const auto& [field, values] : ic.vectorValues) {
        os << (ic.values.empty() ? "" : ", ") << field << " = ";
        print_vector(os, values);
      }
      for (const auto& [field, function] : ic.userFunctions) {
        os << field << " = " << function << " ";
      }
      os << "\n";
    }
    os << "    material properties on ";
    print_names(os, r.materialProperties.targetNames);
    os << ": ";
    print_numbers(os, r.materialProperties.constants);
    os << "\n";
    for (const WallBoundaryConditionOptions& bc : r.wallBoundaryConditions) {
      os << "    wall " << bc.name << " (" << bc.type << ") on ";
      print_names(os, bc.targetNames);
      os << ": ";
      print_numbers(os, bc.userData);
      for (const auto& [dof, function] : bc.userFunctions) {
        os << " " << dof << " = " << function;
      }
      if (!bc.velocity.empty()) {
        os << " velocity = ";
        print_vector(os, bc.velocity);
      }
      os << "\n";
    }
    for (const OpenBoundaryConditionOptions& bc : r.openBoundaryConditions) {
      os << "    open " << bc.name << " on ";
      print_names(os, bc.targetNames);
      os << ": pressure = " << bc.pressure
         << (bc.useTotalPressure ? " (total entering)" : " (static)");
      if (!bc.velocity.empty()) {
        os << ", velocity = ";
        print_vector(os, bc.velocity);
      }
      os << "\n";
    }
    for (const InflowBoundaryConditionOptions& bc : r.inflowBoundaryConditions) {
      os << "    inflow " << bc.name << " on ";
      print_names(os, bc.targetNames);
      os << ": velocity = ";
      if (bc.velocity.empty()) {
        os << bc.userFunctions.at("velocity");
      }
      else {
        print_vector(os, bc.velocity);
      }
      os << "\n";
    }
    for (const SymmetryBoundaryConditionOptions& bc : r.symmetryBoundaryConditions) {
      os << "    symmetry " << bc.name << " on ";
      print_names(os, bc.targetNames);
      os << "\n";
    }
    os << "    output " << r.output.fileName << " every " << r.output.frequency
       << " steps: ";
    print_names(os, r.output.variables);
    os << "\n";
    if (!r.solutionNorm.targetNames.empty()) {
      os << "    solution norm to " << r.solutionNorm.fileName << " every "
         << r.solutionNorm.outputFrequency << " steps on ";
      print_names(os, r.solutionNorm.targetNames);
      os << ":";
      for (const auto& [dof, function] : r.solutionNorm.dofUserFunctions) {
        os << " " << dof << " - " << function;
      }
      os << "\n";
    }
    if (r.timeStepControl.targetCourant > 0.0) {
      os << "    time step control: target Courant "
         << r.timeStepControl.targetCourant << ", change factor "
         << r.timeStepControl.changeFactor << "\n";
    }
  }

  const TimeIntegratorOptions& t = options.timeIntegrator;
  os << "  time integrator " << t.name << ": " << t.numSteps
     << (t.adaptive ? " adaptive steps, the first of " : " steps of ")
     << t.timeStep << " from t = " << t.startTime << ", realms ";
  print_names(os, t.realmNames);
  os << ", steady-state residual " << t.steadyStateNonlinearResidual << "\n";
}

} // namespace mare
