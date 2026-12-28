Simulation:
  name: Pipe-Prescribed-Pressure

linear_solvers:

  - name: solve_velocity
    type: tpetra
    method: gmres
    preconditioner: jacobi
    preconditioner_update: keep
    tolerance: 1e-8
    max_iterations: 1000
    kspace: 200
    output_level: 0

  - name: solve_pressure
    type: tpetra
    method: gmres
    preconditioner: muelu
    muelu_xml_file_name: xml/muelu.xml
    preconditioner_update: keep
    tolerance: 1e-5
    max_iterations: 100
    kspace: 100
    output_level: 0

realms:

  - name: fluidRealm
    mesh: mesh/3d_tet4_pipe_snapped.exo
    use_edges: no

    equation_systems:
      name: theEqSys
      max_iterations: 1

      solver_system_specification:
        velocity: solve_velocity
        pressure: solve_pressure

      systems:
        - LowMachEOM:
            name: myLowMach
            max_iterations: 2
            convergence_tolerance: 1e-8
            solve_continuity: no

    initial_conditions:
      - constant: ic_1
        target_name: block_1
        value:
          velocity: [0.0, 0.0, 0.0]

      # p = 200 (0.2 - z), kept: continuity is not solved
      - user_function: ic_2
        target_name: block_1
        user_function_name:
          pressure: poiseuille_pipe

    material_properties:
      target_name: block_1
      specifications:
        - name: density
          type: constant
          value: 1.0

        - name: viscosity
          type: constant
          value: 1.0e-3

    solution_options:
      name: myOptions

      options:

      - pde_contributions:
          velocity: [diffusion, pressure]
          pressure: [advection]

    boundary_conditions:

    - open_boundary_condition: bc_left
      target_name: surface_2
      open_user_data:
        pressure: 40.0
        velocity: [0.0, 0.0, 0.0]

    - open_boundary_condition: bc_right
      target_name: surface_1
      open_user_data:
        pressure: 0.0
        velocity: [0.0, 0.0, 0.0]

    - wall_boundary_condition: bc_wall
      target_name: surface_3
      wall_user_data:
        velocity: [0.0, 0.0, 0.0]

    solution_norm:
      output_frequency: 1
      file_name: cvfemPipePrescribedPressure.dat
      spacing: 22
      precision: 15
      target_name: block_1
      dof_user_function_pair:
       - [velocity, poiseuille_pipe]

    output:
      output_data_base_name: cvfemPipePrescribedPressure.e
      output_frequency: 1
      output_node_set: no
      output_variables:
       - velocity
       - pressure
       - dpdx
       - velocity_exact
       - velocity_error
       - viscosity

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
        - fluidRealm
