"""Participants receive public inputs. Evaluators retain reference data."""

from . import catalog, runner
from .diagnostics import operation
from .participants import interact


@operation("model evaluation")
def evaluate(
    path, suite, name, answer, *, revision, limit=None, seed=0, trials=1, allow_code=False
):
    """Call answer(prompt, trial) -> {"output": str, ...} on unmodified public prompts."""
    if suite.startswith("tau-"):
        raise ValueError("use evaluate_agent for interactive cases")
    if suite == "humaneval" and not allow_code:
        raise ValueError("code execution requires allow_code=True")
    return runner.run(
        path,
        catalog.load(suite),
        name,
        lambda case, t: answer(case.prompt, t),
        settings={"mode": "model", "revision": revision},
        limit=limit,
        seed=seed,
        trials=trials,
    )


@operation("agent evaluation")
def evaluate_agent(path, suite, name, factory, *, revision, limit=None, seed=0, trials=1):
    """factory(trial) creates fresh (agent, simulator) clients with chat(messages,tools=None)."""
    if suite not in ("tau-airline", "tau-retail"):
        raise ValueError("select a tau suite")

    def episode(case, trial):
        agent, user = factory(trial)
        if agent is user:
            raise ValueError("separate user and agent contexts required")
        trajectory = interact(suite[4:], case, agent, user)
        return dict(
            output=trajectory,
            usage={k: getattr(v, "calls", None) for k, v in [("agent", agent), ("user", user)]},
        )

    return runner.run(
        path,
        catalog.load(suite),
        name,
        episode,
        settings={"mode": "agent", "revision": revision},
        limit=limit,
        seed=seed,
        trials=trials,
    )
