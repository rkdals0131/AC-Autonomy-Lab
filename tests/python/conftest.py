"""pytest setup for tests/python: the `slow` marker.

`pixi run test-fast` deselects it (-m "not slow"), `pixi run test-python` runs everything (tools/run_pytest.py).
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: acados codegen/compile, model fits, long DynEnv closed loops, ROS bring-up (not in test-fast)")
