"""Nonlinear MPC (acados) for the laplab drivers.

    model_st.py   single-track model distilled from the DynEnv double-track model (fit_st), pedal map
    ocp.py        Frenet tracking OCP (MpcConfig, build_solver -> MpcSolver), build cache outside the repo
    driver.py     MpcDriver and the bench factory make(path, vehicle, params, course=None)
    evaluate.py   offline checks: model fit, solver timing, DynEnv skidpad / circuit scenarios
    refs.py       references along the path: curvature, corridor, speed target
"""
