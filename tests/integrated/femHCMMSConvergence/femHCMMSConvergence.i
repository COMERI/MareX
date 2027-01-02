Simulation:
  name: Steady-Heat-Conduction-MMS-Convergence

linear_solvers:

  - name: solve_scalar
    type: tpetra
    method: gmres
    preconditioner: muelu
    muelu_xml_file_name: xml/muelu.xml
    preconditioner_update: keep
    tolerance: 1e-12
    max_iterations: 1000
    kspace: 200
    output_level: 0

realms:

  - name: realm_1
    mesh: mesh/cube_tet10_8_perturbed.exo
    use_edges: no

    equation_systems:
      name: theEqSys
      max_iterations: 1

      solver_system_specification:
        temperature: solve_scalar

      systems:
        - HeatConduction:
            name: myHC
            max_iterations: 1
            convergence_tolerance: 1e-5

    initial_conditions:
      - constant: ic_1
        target_name: block_1
        value:
         temperature: 0.0

    material_properties:
      target_name: block_1
      specifications:
        - name: density
          type: constant
          value: 1.0
        - name: thermal_conductivity
          type: constant
          value: 1.0
        - name: specific_heat
          type: constant
          value: 1.0

    solution_options:
      name: myOptions
      use_fem: yes
      temperature_penalty_factor: 2.0

      options:

      - pde_contributions:
          temperature: [diffusion, steady_3d_thermal]

    boundary_conditions:

    - wall_boundary_condition: bc_mms
      target_name: [surface_1, surface_2, surface_3, surface_4, surface_5, surface_6]
      wall_user_data:
        user_function_name:
          temperature: steady_3d_thermal

    solution_norm:
      output_frequency: 1
      file_name: femHCMMSConvergence.dat
      spacing: 22
      precision: 15
      target_name: block_1
      dof_user_function_pair:
       - [temperature, steady_3d_thermal]

    output:
      output_data_base_name: femHCMMSConvergence.e
      output_frequency: 1
      output_node_set: no
      output_variables:
       - temperature
       - temperature_exact
       - temperature_error

Time_Integrators:
  - StandardTimeIntegrator:
      name: ti_1
      start_time: 0
      termination_step_count: 1
      time_step: 1.0
      time_stepping_type: fixed
      time_step_count: 0
      second_order_accuracy: no

      realms:
        - realm_1
