"""Nonlinear MPC (acados) for the laplab drivers.

    model_st.py   single-track model distilled from the DynEnv double-track model (fit_st), pedal map
    ocp.py        Frenet tracking OCP (MpcConfig, build_solver -> MpcSolver), build cache outside the repo
    corridor.py   corridor of a course around its reference path (course.corridor when the course has it)
    driver.py     MpcDriver and the bench factory make(path, vehicle, params, course=None)
    evaluate.py   offline checks: model fit, solver timing, DynEnv skidpad / circuit scenarios

Everything fitted or track related reaches the solver as runtime parameters, so the generated C code holds no
game-derived numbers and one build serves every model and course (docs/10_nmpc.md).
"""
