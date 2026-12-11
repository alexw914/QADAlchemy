# run_workflow provides the orchestration functions and supports top-level await.
from runpy import run_path

run_validation = run_path(
    ".agents/skills/qad-validation/scripts/validate_workflow.py"
)["run_validation"]
summary = await run_validation(
    args, agent=agent, parallel=parallel, pipeline=pipeline, phase=phase, log=log
)
summary
