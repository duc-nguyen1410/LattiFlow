"""Reactions of scalars, for :meth:`lattiflow.Simulation.set_reaction`: ready laws, and the recording
of a formula written as a Python function (also for :meth:`lattiflow.Simulation.set_viscosity`).

A ready law costs less time per step than the same rate written as a formula::

    sim.set_reaction("c", lf.reactions.logistic(r=2.0))
    sim.set_reaction("c", lambda c: 2.0 * c * (1 - c))      # the same rate
"""

from __future__ import annotations

import inspect as _inspect
import warnings as _warnings

import numpy as _np

from . import _core

__all__ = ["decay", "logistic", "michaelis_menten", "second_order"]

_OP = _core.formula_operations()  # name -> number (Formula::Op of lattiflow.hpp)
#: density change by the constant part of a force formula: a warning above it. As large as that of a flow at
#: Mach 0.3, the limit of the Mach number in preflight.py (half its square)
CONSTANT_FORCE = 0.05


class _Law:
    """A ready law. parts(own, index, factor): its (operation, value) list for scalar ``own``;
    index(name): the number of a scalar; factor: time step, for a rate per step."""

    def __init__(self, text, parts):
        self.text, self.parts = text, parts

    def __repr__(self):
        return self.text


def _number(name, value, positive=False):
    v = float(value)
    if not _np.isfinite(v) or positive and v <= 0:
        raise ValueError(f"{name} must be a {'positive' if positive else 'finite'} number, got {value!r}")
    return v


class _Formula:
    """A function marked by :func:`formula`."""

    def __init__(self, function):
        self.function = function

    def __call__(self, *args):  # where a call takes a plain function
        return self.function(*args)


def formula(function) -> _Formula:
    """Marks a function that the solver evaluates itself in every cell, on the GPU too, in place of
    Python: for the ``acceleration`` of :meth:`lattiflow.Simulation.set_body_force_field` and the
    ``field`` of :meth:`lattiflow.Simulation.set_scalar_source`::

        sim.set_body_force_field(acceleration=lf.formula(
            lambda x, y, t: (A * np.sin(k * x - omega * t), 0.0)))
        sim.set_body_force_field(acceleration=lf.formula(lambda u, v, c: (-a * c * u, -a * c * v)))

    The names of its arguments say what it reads: the position ``x``, ``y``, ``z`` (m), the time ``t``
    (s), and in a force also the velocity ``u``, ``v``, ``w`` (m/s) and the scalars by their names
    (``c0`` to ``c3`` without a name). The function is called once to record its operations, so its
    constants are those of that call. What it can use: see :meth:`lattiflow.Simulation.set_reaction`.
    :meth:`~lattiflow.Simulation.set_reaction`, :meth:`~lattiflow.Simulation.set_viscosity` and the
    ``buoyancy`` of :meth:`~lattiflow.Simulation.add_scalar` need no marker."""
    if not callable(function) or isinstance(function, _Law):
        raise TypeError(f"formula() marks a function, got {type(function).__name__}")
    return _Formula(function)


def _named(names, function):
    """``function`` with the argument names ``names``, for a formula whose scalars have the names that
    the user chose. It can also be called with arrays, to plot it."""
    names = [str(n) for n in names]
    if len(set(names)) != len(names):
        raise ValueError(f"the names must differ, got {', '.join(names)}")

    def f(*args, **kwargs):
        kwargs.update(zip(names, args))
        return function(*(kwargs[n] for n in names))

    f.__signature__ = _inspect.Signature(
        [_inspect.Parameter(n, _inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names])
    return f


def decay(k: float) -> _Law:
    """First-order decay of the scalar itself, ``-k C`` (k in 1/s; negative: growth)."""
    k = _number("k", k)
    return _Law(f"decay(k={k:g})", lambda own, index, dt: [("Decay", own), ("Constant", k * dt)])


def logistic(r: float, capacity: float = 1.0) -> _Law:
    """Logistic growth of the scalar itself, ``r C (1 - C / capacity)`` (r in 1/s)."""
    r, K = _number("r", r), _number("capacity", capacity, True)
    return _Law(f"logistic(r={r:g}, capacity={K:g})", lambda own, index, dt: [
        ("Logistic", own), ("Constant", r * dt), ("Constant", 1.0 / K)])


def michaelis_menten(v_max: float, k_m: float) -> _Law:
    """Uptake of the scalar itself by an enzyme, ``-v_max C / (k_m + C)``: v_max in the scalar's unit
    per second, k_m the value with half of the largest rate."""
    v, m = _number("v_max", v_max), _number("k_m", k_m, True)
    return _Law(f"michaelis_menten(v_max={v:g}, k_m={m:g})", lambda own, index, dt: [
        ("MichaelisMenten", own), ("Constant", v * dt), ("Constant", m)])


def second_order(k: float, a, b) -> _Law:
    """``k A B`` for two scalars given by name (or number). For a + b -> p with the rate k A B, set
    ``second_order(-k, "a", "b")`` for a and for b, and ``second_order(k, "a", "b")`` for p."""
    k = _number("k", k)
    return _Law(f"second_order(k={k:g}, {a}, {b})", lambda own, index, dt: [
        ("SecondOrder", index(a)), ("Constant", k * dt), ("Constant", float(index(b)))])


_UFUNCS = {_np.add: "Add", _np.subtract: "Subtract", _np.multiply: "Multiply",
           _np.true_divide: "Divide", _np.power: "Power", _np.minimum: "Minimum",
           _np.maximum: "Maximum", _np.less: "Less", _np.less_equal: "LessEqual", _np.exp: "Exp",
           _np.log: "Log", _np.sqrt: "Sqrt", _np.sin: "Sin", _np.cos: "Cos", _np.tanh: "Tanh",
           _np.absolute: "Abs"}


class _Term(_np.lib.mixins.NDArrayOperatorsMixin):
    """A value inside a formula while it is recorded: ``ops`` are the operations that leave it on the
    stack of formula.hpp."""

    def __init__(self, ops):
        self.ops = ops

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method != "__call__" or kwargs:
            raise TypeError(f"a formula cannot use np.{ufunc.__name__} in this form")
        if ufunc is _np.negative:
            return -1.0 * self
        if ufunc is _np.positive:
            return self
        if ufunc in (_np.greater, _np.greater_equal):  # b < a
            return (_np.less if ufunc is _np.greater else _np.less_equal)(args[1], args[0])
        if ufunc in (_np.square, _np.power) and (ufunc is _np.square or _is_two(args[1])) \
                and len(args[0].ops) == 1:
            return args[0] * args[0]
        if ufunc is _np.square:
            return args[0] ** 2.0
        if ufunc not in _UFUNCS:
            raise TypeError(f"a formula cannot use np.{ufunc.__name__}; it can use + - * / **, < <= > >=, "
                            "np.where, and np." + ", np.".join(sorted(
                                f.__name__ for f in _UFUNCS if f.nin == 1 or f in (_np.minimum, _np.maximum))))
        return _Term(sum((_ops(a) for a in args), []) + [(_UFUNCS[ufunc], 0.0)])

    def __array_function__(self, func, types, args, kwargs):
        if func is _np.where and len(args) == 3 and not kwargs:
            return _Term(sum((_ops(a) for a in args), []) + [("Where", 0.0)])
        raise TypeError(f"a formula cannot use np.{getattr(func, '__name__', func)}")

    def __bool__(self):
        raise TypeError("a formula is recorded once, before any value is known: use "
                        "np.where(condition, a, b) in place of if, and, or, min and max")

    def __float__(self):
        raise TypeError("a formula needs the functions of numpy, e.g. np.exp(c) in place of math.exp(c)")

    def _no_equality(self, other):
        raise TypeError("a formula cannot compare with == or !=; use <, <=, > or >=")

    __eq__ = __ne__ = _no_equality
    __hash__ = None


def _is_two(v):
    return not isinstance(v, _Term) and _np.ndim(v) == 0 and v == 2


def _ops(v):
    """The operations of a term or a number."""
    if isinstance(v, _Term):
        return v.ops
    if _np.ndim(v) != 0:
        raise TypeError("a formula cannot use an array; a source per cell is the field= of "
                        "set_scalar_source")
    return [("Constant", _number("a constant of the formula", v))]


def _call(function, args):
    """``function`` with ``args``, a dictionary of values by argument name."""
    args = dict(args)
    return function(*(args.pop(p.name) for p in _inspect.signature(function).parameters.values()
                      if p.kind is p.POSITIONAL_ONLY and p.name in args), **args)


def drag_limit(solver) -> float:
    """The drag -k u of a force formula that a run of ``solver`` holds, k per time step: 0.33, or 0.2 with tau
    above 1.5. BGK, with an eddy viscosity too (a weak flow has none): at most 2 (tau - 1/2). TRT and MRT: at
    most 0.2 + 40 (tau - 1/2), which counts below tau = 0.5033. Linear analysis over all wavelengths, and runs
    (docs/source-sponge-guide.md)."""
    tau = solver.tau(0) if callable(solver.tau) else solver.tau
    limit = 0.33 if tau <= 1.5 else 0.2
    near = {"bgk": 2 * tau - 1, "trt": 0.2 + 40 * (tau - 0.5), "mrt": 0.2 + 40 * (tau - 0.5)}
    return min(limit, near.get(solver.collision, limit))


def _force_inputs(solver):
    """The values that the force formula of ``solver`` reads now, at about 10^5 cells (of level 0), without the
    velocity: (the slices that pick the cells, a dictionary of values by argument name)."""
    index, names, axes, _, dt, *_ = solver._force_inputs
    reads = set(_inspect.signature(solver._force_formula.function).parameters)
    refined = callable(solver.tau)
    level = {"level": 0} if refined else {}
    skip = max(1, int((_np.prod(solver.shape) / 1e5) ** (1 / solver.dim)))
    some = (slice(None, None, skip),) * solver.dim
    args = {n: solver.scalar(index(n), **level)[some] for n in names if n in reads}
    x = _np.meshgrid(*(_np.arange(n)[::skip] + 0.5 * refined for n in solver.shape), indexing="ij")
    args.update({a: axes[a][0] + axes[a][1] * p for a, p in zip("xyz", x) if a in reads and a in axes})
    if "t" in reads and "t" not in args:
        args["t"] = solver.time_step * dt
    return some, args


def drag_rate(solver) -> float:
    """The largest k of the force formula of ``solver``, per time step (of level 0): the decrease of a
    force component with its velocity component, -dF/du, at rest and at the largest speed expected (or
    that of the flow now), at about 10^5 fluid cells. 0 without a formula that reads the velocity."""
    if solver._force_formula is None:
        return 0.0
    function = solver._force_formula.function
    *_, factor, _, unit, speed = solver._force_inputs
    reads = set(_inspect.signature(function).parameters)
    letters = "uvw"[:solver.dim]
    if not reads & set(letters):
        return 0.0
    refined = callable(solver.tau)  # RefinedSolver: the values of level 0, where the time step is longest
    level = {"level": 0} if refined else {}
    if speed is None:
        speed = float(_np.nan_to_num(_np.abs(solver.velocity(**level)), posinf=0.0).max())  # also after a blow-up
    some, args = _force_inputs(solver)
    step = 1e-3 * (speed or 1e-3)
    fluid = True if refined else (solver.geometry[some] == 0) | (solver.geometry[some] >= 128)
    k = 0.0
    for a, letter in enumerate(letters):
        if letter not in reads or letter in args:
            continue
        for u in (0.0, speed, -speed):
            force = [_call(function, {**{n: 0.0 for n in letters if n in reads}, **args, letter: (u + d) * unit})[a]
                     for d in (step, -step)]
            slope = _np.where(fluid, (_np.asarray(force[1]) - force[0]) * factor / (2 * step), 0.0)
            k = max(k, float(_np.nanmax(slope)))
    return k


def warn_strong_drag(solver) -> None:
    """At the start of a run, once per formula: a warning if :func:`drag_rate` of ``solver`` is above
    :func:`drag_limit`."""
    if solver._drag_seen:
        return
    solver._drag_seen = True
    k, limit = drag_rate(solver), drag_limit(solver)
    if k > limit:
        _warnings.warn(": ".join(strong_drag(k, limit, solver.collision)), stacklevel=4)


def constant_force(solver) -> tuple[float, int, float]:
    """The density difference that the mean of the force formula of ``solver`` makes between the two ends of a box
    that is not periodic: (difference over the density, axis, mean of that component in the units of the formula),
    for the axis where it is largest. (0, 0, 0) without a formula. The flow counts as at rest, so a drag is no part.

    A constant force F per cell is held by a pressure that grows by F per cell, and on the lattice pressure is
    density, p = rho / 3: over n cells the density changes by 3 F n."""
    from .post import periodic_axes
    worst = (0.0, 0, 0.0)
    if solver._force_formula is None:
        return worst
    function = solver._force_formula.function
    factor = solver._force_inputs[3]
    some, args = _force_inputs(solver)
    letters = set("uvw"[:solver.dim]) & set(_inspect.signature(function).parameters)
    force = _call(function, {**{n: 0.0 for n in letters}, **args})
    ids = solver.geometry
    fluid = ((ids == 0) | (ids >= 128))[some]
    for a in set(range(solver.dim)) - set(periodic_axes(solver)):
        mean = float(_np.nanmean(_np.broadcast_to(force[a], fluid.shape)[fluid]))
        layers = int(fluid.any(axis=tuple(b for b in range(solver.dim) if b != a)).sum()) * some[a].step
        if "ice" in solver._in_use:  # all between the two walls: the ice can melt
            layers = solver.shape[a] - 2
        density = 3 * abs(mean) * factor * layers
        if density > worst[0]:
            worst = density, a, mean
    return worst


def warn_constant_force(solver) -> None:
    """At the start of a run, once per formula: a warning if :func:`constant_force` of ``solver`` is above
    ``CONSTANT_FORCE``."""
    if solver._constant_seen:
        return
    solver._constant_seen = True
    density, axis, mean = constant_force(solver)
    if density > CONSTANT_FORCE:
        _warnings.warn(": ".join(large_constant_force(density, axis, mean)), stacklevel=4)


def large_constant_force(density, axis, mean) -> tuple[str, str]:
    """What is wrong with a force formula of this ``mean`` along ``axis``, which changes the density by the part
    ``density`` across the box, and what to change."""
    letter = "xyz"[axis]
    return (f"the force formula has a large constant part: its {letter} component is {mean:.3g} on average, which changes "
            f"the density of the fluid by up to {100 * density:.2g} % across the box (above {100 * CONSTANT_FORCE:g} %)",
            f"subtract {mean:.3g} from the {letter} component of the formula. Between walls a constant force changes only the "
            "pressure, not the flow. If it has to stay, use a lower lattice_velocity")


def strong_drag(k, limit, collision) -> tuple[str, str]:
    """What is wrong with a drag ``k`` above ``limit``, both per time step, and what to change for this
    ``collision``. A smaller time step does not help BGK near tau = 1/2: its limit falls with it."""
    if limit in (0.33, 0.2) or collision != "bgk":
        change = f"use a time step {k / (limit if limit == 0.33 else 0.2):.2g} times smaller (a lower lattice_velocity)"
    else:
        change = "use collision='trt', which holds 0.2 or more"
    return (f"the force formula takes {k:.3g} of the velocity away per time step, above {limit:.3g}, and the run "
            "can blow up", change + ", or a weaker drag")


def warn_fast_reaction(solver) -> None:
    """At the start of a run, once per reaction: a warning if the reactions of ``solver`` change a scalar by
    more than its own size in one time step (of level 0)."""
    if solver._reaction_seen:
        return
    solver._reaction_seen = True
    k = solver._c.reaction_speed()
    if k > 1:
        _warnings.warn(": ".join(fast_reaction(k)), stacklevel=4)


def fast_reaction(k) -> tuple[str, str]:
    """What is wrong with reactions of the speed ``k`` per time step, and what to change."""
    return (f"the reaction is too fast for the time step, its rate times the time step is {k:.3g}: above 1 the "
            "result is not accurate, above 2 the run can blow up",
            f"use a time step at least {k:.2g} times smaller (a lower lattice_velocity), or a slower reaction")


def record(reaction, own, index, names, axes, dt, what="reaction", rates=None, components=None):
    """The lists (operations, values) of a reaction per time step, or of another formula (what).

    reaction: a function or a ready law; own: number of the reacting scalar; index(name): number of
    a scalar; names: the scalars that a formula can read; axes: letter -> (offset, step) of the
    position of cell i, offset + step i; rates: other argument -> (operation, factor); dt: factor of
    the result; components: the function returns that many values, and a list of each is returned."""
    rates = rates or {}
    if isinstance(reaction, _Formula):
        reaction = reaction.function
    if isinstance(reaction, _Law) and what == "reaction":
        ops = reaction.parts(own, index, dt)
    elif callable(reaction):
        args = {}
        for p in _inspect.signature(reaction).parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TypeError(f"a {what} names its arguments: *args and **kwargs are not possible")
            if p.name in names:
                args[p.name] = _Term([("Scalar", float(index(p.name)))])
            elif p.name in axes:
                lo, h = axes[p.name]
                args[p.name] = lo + h * _Term([(p.name.upper(), 0.0)])
            elif p.name in rates:
                op, factor = rates[p.name]
                args[p.name] = factor * _Term([(op, 0.0)])
            elif p.default is p.empty:
                raise ValueError(f"the {what} has the argument {p.name!r}; it can have "
                                 f"{''.join(r + ', ' for r in rates)}the scalars "
                                 f"{', '.join(names) or '(none has a name)'} and the position "
                                 f"{', '.join(axes)}")
        value = _call(reaction, args)
        if components is not None and (not isinstance(value, (tuple, list)) or len(value) != components):
            raise ValueError(f"the {what} must return {components} components, one per axis")
        parts = [_ops(v) + ([] if dt == 1.0 else [("Constant", dt), ("Multiply", 0.0)])
                 for v in (value if components is not None else [value])]
        if components is not None:
            return [[_OP[o] for o, _ in p] for p in parts], [[float(v) for _, v in p] for p in parts]
        ops = parts[0]
    else:
        raise TypeError(f"a {what} is a function{', a law of lattiflow.reactions' if what == 'reaction' else ''}"
                        f" or None, got {type(reaction).__name__}")
    return [_OP[o] for o, _ in ops], [float(v) for _, v in ops]
