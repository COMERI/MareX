Simulation:
  name: Developing-Pipe-Stokes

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

realms:

  - name: fluidRealm
    mesh: mesh/3d_tet4_pipe_snapped.exo
    use_edges: no

    equation_systems:
      name: theEqSys
      max_iterations: 1

      solver_system_specification:
        velocity: solve_velocity

      systems:
        - MomentumEOM:
            name: myMomentum
            max_iterations: 2
            convergence_tolerance: 1e-8

    initial_conditions:
      - constant: ic_1
        target_name: block_1
        value:
          velocity: [0.0, 0.0, 0.0]

    material_properties:
      target_name: block_1
      specifications:
        # Re = rho U D / mu = 0.05; the solution does not depend on the density
        - name: density
          type: constant
          value: 1.0e-3

        - name: viscosity
          type: constant
          value: 1.0e-3

    solution_options:
      name: myOptions

      options:

      - pde_contributions:
          velocity: [diffusion, body_force]

      # -dp/dz of the laboratory case: (40 - 0) / 0.2
      - source_term_parameters:
          velocity: [0.0, 0.0, 200.0]

    boundary_conditions:

    - inflow_boundary_condition: bc_left
      target_name: surface_2
      inflow_user_data:
        velocity: [0.0, 0.0, 2.5]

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
      file_name: cvfemDevelopingPipeStokes.dat
      spacing: 22
      precision: 15
      target_name: block_1
      dof_user_function_pair:
       - [velocity, poiseuille_pipe]

    output:
      output_data_base_name: cvfemDevelopingPipeStokes.e
      output_frequency: 1
      output_node_set: no
      output_variables:
       - velocity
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
