"""The steps in the window of the home page: steps.toml, without those that this version of LattiFlow cannot run.

    python docs/home/steps.py        # lists the steps, and why one is left out

A step is left out if its script calls a method of lattiflow.Simulation, or gives
it a parameter, that the package in python/lattiflow does not have. So one
steps.toml serves the site of the released version and that of the next one.
"""
import ast
import pathlib
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read():
    """All tabs with all steps."""
    return tomllib.loads((HERE / "steps.toml").read_text(encoding="utf-8"))["tab"]


def methods(root):
    """The methods of lattiflow.Simulation, each with the names of its parameters."""
    for file in sorted((root / "python/lattiflow").glob("*.py")):
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ClassDef) and node.name == "Simulation":
                return {f.name: [a.arg for a in f.args.args + f.args.kwonlyargs]
                        for f in node.body if isinstance(f, ast.FunctionDef)}


def missing(name, known):
    """The calls sim.method(parameter=...) of a script that Simulation does not have."""
    out = []
    for call in ast.walk(ast.parse((HERE / "scripts" / f"{name}.py").read_text(encoding="utf-8"))):
        if isinstance(call, ast.Call) and ast.unparse(call.func).startswith("sim."):
            method = call.func.attr
            if method not in known:
                out.append(method)
            else:
                out += [f"{method}({k.arg}=)" for k in call.keywords if k.arg not in known[method]]
    return out


def left_out(root=ROOT):
    """The steps that the page does not show: {script: reason}."""
    known, out = methods(root), {}
    steps = [step for tab in read() for step in tab["step"]]
    for step in steps:
        calls = missing(step["script"], known)
        if calls:
            out[step["script"]] = "Simulation has no " + ", ".join(calls)
    for step in steps:
        if step.get("instead_of") not in (None, *out):
            out[step["script"]] = f"the page has {step['instead_of']}"
    return out


def tabs(root=ROOT):
    """The tabs and steps that the page shows."""
    table, out = read(), left_out(root)
    for tab in table:
        tab["step"] = [step for step in tab["step"] if step["script"] not in out]
    return [tab for tab in table if tab["step"]]


if __name__ == "__main__":
    reasons = left_out()
    for tab in read():
        print(tab["title"])
        for step in tab["step"]:
            print(f"    {step['script']:24s}{'left out: ' + reasons[step['script']] if step['script'] in reasons else 'shown'}")
