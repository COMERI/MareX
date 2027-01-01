Simulation:
  name: Pipe-Pressure-Drop

linear_solvers:

  - name: solve_velocity
    type: tpetra
    method: gmres
    preconditioner: symmetric_gauss_seidel
    preconditioner_update: reuse
    tolerance: 1e-5
    max_iterations: 50
    kspace: 50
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

    time_step_control:
      target_courant: 0.2
      time_step_change_factor: 1.25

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
            convergence_tolerance: 1e-10

    initial_conditions:
      - constant: ic_1
        target_name: block_1
        value:
          velocity: [0.0, 0.0, 0.0]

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
      open_penalty_factor: 2.0

      options:

      - pde_contributions:
          velocity: [lumped_time_advection_diffusion, pressure]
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
      file_name: cvfemPipePressureDrop.dat
      spacing: 22
      precision: 15
      target_name: block_1
      dof_user_function_pair:
       - [velocity, poiseuille_pipe]

    output:
      output_data_base_name: cvfemPipePressureDrop.e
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
      termination_step_count: 20
      time_step: 1.0e-4
      time_stepping_type: adaptive
      time_step_count: 0
      second_order_accuracy: no

      realms:
        - fluidRealm
