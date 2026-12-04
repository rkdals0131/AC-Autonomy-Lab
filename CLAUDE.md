# AC-Autonomy-Lab contributor rules

## Comments
- Comments state only external constraints that cannot be changed inside the project. Any other comment is slop.
- Enforce internal invariants with code, lint and tests, not comments.
- Every subagent brief includes passing `pixi run lint-comments`.

`tools/lint_comments.py` checks every Python, C/C++ and Lua file outside `docs/` and `third_party/`: no task code
names, doc section references, dates, history or self-justification phrases; module docstrings <= 8 lines, other
docstrings <= 4; comment runs <= 3 lines. A longer external-constraint comment starts with
`EXT(<boundary>):` (boundaries listed in `EXT_BOUNDARIES`); the phrase rules still apply to it. History belongs in
git log and docs/.

## Running
- Run everything through pixi (`pixi run <task>`); the global PATH may hold another Python.
- From a git worktree, use `pixi run --manifest-path <main checkout>/pixi.toml <task>` with the worktree as the
  current folder; `test-fast`, `test-python` and `lint-comments` then act on the worktree.
- `pixi run lint-comments`, `pixi run test-fast` (pytest without `@pytest.mark.slow`; includes the comment lint),
  `pixi run test-python` (everything), `pixi run test` (colcon build + C++ + Python).

## Tests
- Tests check real behaviour of a feature end to end against thresholds that matter. No per-function mirrors of
  the implementation and no smoke tests.
- Long tests (acados codegen, model fits, long closed loops, ROS bring-up) carry `@pytest.mark.slow`.
- ROS tests run on their own ROS domain and shared-memory namespace, never the game's.

## Public repository
- Never commit game or mod files, track data (`tracks/*`), recordings, `data/`, fitted model files, ONNX or MCAP.
