"""Smoke test of the learning / optimal-control part of the pixi env.

    pixi run check-env                 # torch CUDA + ONNX + acados
    pixi run check-env --skip-acados

torch: CUDA available, a GPU matmul, a tiny MLP exported to ONNX and run with
onnxruntime (CUDA and CPU providers). acados: a kinematic-bicycle OCP rendered by
acados_template (t_renderer), compiled with CMake/Ninja/MSVC and solved with
SQP + HPIPM. All generated files go to a temp directory, never into the repo.
"""
import argparse
import os
import sys
import tempfile

import numpy as np


def check_torch_onnx(tmp):
    import torch

    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm {'.'.join(map(str, torch.cuda.get_device_capability(0)))})")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float64)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float64)
    err = ((a @ b).cpu() - a.cpu() @ b.cpu()).abs().max().item()
    assert err < 1e-9, f"GPU matmul differs from CPU by {err}"
    print(f"GPU matmul ok (max |GPU - CPU| = {err:.1e})")

    import onnx
    import onnxruntime as ort

    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.Tanh(), torch.nn.Linear(64, 2)).eval()
    x = torch.randn(16, 8)
    path = os.path.join(tmp, "mlp.onnx")
    # verbose=False: the dynamo exporter's progress lines contain emoji that a cp949 console cannot print
    torch.onnx.export(net, (x,), path, input_names=["x"], output_names=["y"],
                      dynamic_shapes=({0: torch.export.Dim("n")},), verbose=False)
    onnx.checker.check_model(onnx.load(path))
    with torch.no_grad():
        ref = net(x).numpy()
    print(f"onnx {onnx.__version__} | onnxruntime {ort.__version__}")
    for providers in (["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]):
        sess = ort.InferenceSession(path, providers=providers)
        y = sess.run(None, {"x": x.numpy()})[0]
        err = float(np.abs(y - ref).max())
        assert sess.get_providers()[0] == providers[0], f"{providers[0]} not used: {sess.get_providers()}"
        assert err < 1e-5, f"{providers[0]}: ONNX output differs from torch by {err}"
        print(f"  {providers[0]}: max |ort - torch| = {err:.1e}")


def check_acados(tmp):
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver, ocp_get_default_cmake_builder

    print(f"ACADOS_SOURCE_DIR = {os.environ.get('ACADOS_SOURCE_DIR')}")
    # kinematic bicycle: x = [px, py, psi, v], u = [a, delta]
    L = 1.55
    px, py, psi, v = (ca.SX.sym(n) for n in ("px", "py", "psi", "v"))
    acc, delta = ca.SX.sym("a"), ca.SX.sym("delta")
    x, u = ca.vertcat(px, py, psi, v), ca.vertcat(acc, delta)
    model = AcadosModel()
    model.name = "kin_bicycle"
    model.x, model.u = x, u
    model.f_expl_expr = ca.vertcat(v * ca.cos(psi), v * ca.sin(psi), v / L * ca.tan(delta), acc)

    ocp = AcadosOcp()
    ocp.model = model
    N, tf = 30, 3.0
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = tf
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    model.cost_y_expr, model.cost_y_expr_e = ca.vertcat(x, u), x
    goal = np.array([10.0, 2.0, 0.0, 5.0])
    ocp.cost.yref = np.concatenate([goal, [0.0, 0.0]])
    ocp.cost.yref_e = goal
    ocp.cost.W = np.diag([1.0, 1.0, 1.0, 0.5, 0.1, 1.0])
    ocp.cost.W_e = 50.0 * np.diag([1.0, 1.0, 1.0, 0.5])
    ocp.constraints.lbu, ocp.constraints.ubu = np.array([-4.0, -0.5]), np.array([4.0, 0.5])
    ocp.constraints.idxbu = np.array([0, 1])
    ocp.constraints.x0 = np.zeros(4)
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.integrator_type = "ERK"
    ocp.solver_options.nlp_solver_type = "SQP"
    ocp.solver_options.globalization = "MERIT_BACKTRACKING"
    ocp.code_gen_options.code_export_directory = os.path.join(tmp, "c_generated_code")

    builder = ocp_get_default_cmake_builder()
    builder.generator = "Ninja"  # the env's MSVC (compilers package) + ninja; the default is a VS 2017 generator
    solver = AcadosOcpSolver(ocp, cmake_builder=builder, verbose=False)
    # initial guess: straight line to the goal at constant speed (v = 0 everywhere makes the steering invisible)
    for k in range(N + 1):
        s = k / N
        solver.set(k, "x", np.array([s * goal[0], s * goal[1], 0.0, 4.0]))
    status = solver.solve()
    xN = solver.get(N, "x")
    print(f"acados status {status}, SQP iterations {solver.get_stats('sqp_iter')}, "
          f"time {1e3 * solver.get_stats('time_tot'):.2f} ms, x_N = {np.round(xN, 2)}")
    del solver  # unloads the solver DLL so the temp dir can be removed
    assert status == 0, f"acados returned status {status}"
    assert np.linalg.norm(xN[:2] - goal[:2]) < 1.0, "the bicycle did not get near the goal"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--skip-acados", action="store_true")
    args = ap.parse_args()
    print(f"python {sys.version.split()[0]}")
    with tempfile.TemporaryDirectory(prefix="check_env_", ignore_cleanup_errors=True) as tmp:
        if not args.skip_torch:
            check_torch_onnx(tmp)
        if not args.skip_acados:
            cwd = os.getcwd()
            os.chdir(tmp)  # acados_template also drops helper files into the cwd
            try:
                check_acados(tmp)
            finally:
                os.chdir(cwd)
    print("check-env: all OK")


if __name__ == "__main__":
    main()
