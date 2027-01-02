Simulation:
  name: Duct-Inflow

linear_solvers:

  - name: solve_velocity
    type: tpetra
    method: gmres
    preconditioner: symmetric_gauss_seidel
    preconditioner_update: reuse
    tolerance: 1e-5
    max_iterations: 100
    kspace: 100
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

  - name: solve_dpdx
    type: tpetra
    method: gmres
    preconditioner: jacobi
    preconditioner_update: keep
    tolerance: 1e-5
    max_iterations: 100
    kspace: 100
    output_level: 0

realms:

  - name: fluidRealm
    mesh: mesh/1x2x10_tet10_0p2_ss6.exo
    use_edges: no

    time_step_control:
      target_courant: 2.0
      time_step_change_factor: 1.25

    equation_systems:
      name: theEqSys
      max_iterations: 1

      solver_system_specification:
        velocity: solve_velocity
        pressure: solve_pressure
        dpdx: solve_dpdx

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
          value: 1.0e-3

        - name: viscosity
          type: constant
          value: 1.0e-5

    solution_options:
      name: myOptions
      use_fem: yes

      options:

      - pde_contributions:
          velocity: [time_advection_diffusion, advection_pstab, pressure]
          pressure: [advection]

      - consistent_mass_matrix_png:
          pressure: yes

    boundary_conditions:

    - inflow_boundary_condition: bc_left
      target_name: surface_1
      inflow_user_data:
        velocity: [0.0, 0.0, 1.0]

    - open_boundary_condition: bc_right
      target_name: surface_2
      open_user_data:
        pressure: 0.0
        use_total_pressure: yes
        velocity: [0.0, 0.0, 0.0]

    - wall_boundary_condition: bc_wall
      target_name: [surface_5, surface_6]
      wall_user_data:
        velocity: [0.0, 0.0, 0.0]

    - symmetry_boundary_condition: bc_sym
      target_name: [surface_3, surface_4]
      symmetry_user_data:

    output:
      output_data_base_name: femDuctInflowTet10.e
      output_frequency: 30
      output_node_set: no
      output_variables:
       - velocity
       - pressure
       - dpdx
       - viscosity

Time_Integrators:
  - StandardTimeIntegrator:
      name: ti_1
      start_time: 0
      termination_step_count: 30
      time_step: 0.01
      time_stepping_type: adaptive
      time_step_count: 0
      second_order_accuracy: no

      realms:
        - fluidRealm
