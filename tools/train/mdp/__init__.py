"""Building blocks ("terms") for training tasks, in the style of Isaac Lab / mjlab's managers.

A task file lists terms per section: observations, actions, commands, rewards, terminations and events. Each entry
is keyed by a name of your choice and holds its settings; "type" picks the building block (it defaults to the
key, so {"action_rate": {"weight": -0.01}} works). Settings other than the reserved ones below are passed to the
block as keyword arguments and checked against what it accepts, so a typo is an error, not a silently ignored
value.

    reserved: type, weight (rewards), scale and noise (observations), success and hold_s (terminations),
              mode (events), comment (any)

Your own blocks: the task lists Python files ("code": ["my_terms.py"], next to the task file); every public
function or class defined in them can be used by name in any section, like a built-in block (an event gives its
"mode" in the task, or as an attribute: my_event.mode = "reset").

A building block is a plain function, or a class when it keeps state between steps:

    @register("reward")
    def lin_vel_z_l2(env):                        # -> (num_envs,) array
        return env.base_lin_vel()[:, 2] ** 2

    @register("reward")
    class feet_air_time:
        def __init__(self, env, part="feet", target_s=0.5): ...
        def __call__(self, env): ...              # -> (num_envs,) array
        def reset(self, ids): ...                 # robots that start a new episode

Signatures per section (after env, the settings):
    observation   fn(env) -> (N, k)         reward       fn(env) -> (N,)       termination fn(env) -> (N,) bool
    event         startup: fn(env, model)   reset: fn(env, ids)   interval: class with step(env), reset(ids)
    command       class: value (N, k), reset(ids), step(dt), metrics(env) -> dict
    action        class: size, edit_spec(spec, src) (classmethod, before compiling), process(actions) -> targets
"""
from __future__ import annotations

import functools
import inspect

KINDS = ("observation", "action", "command", "reward", "termination", "event")
REGISTRY: dict[str, dict[str, object]] = {k: {} for k in KINDS}
RESERVED = {"type", "weight", "scale", "noise", "comment", "mode", "success", "hold_s"}
CUSTOM: dict[str, object] = {}  # the task's own blocks (load_code)


class TaskError(ValueError):
    """A mistake in a task file (unknown building block or setting, missing part...)."""


def register(kind: str, name: str | None = None, aliases: tuple[str, ...] = (), mode: str | None = None):
    """Adds a building block to the library under its name (and older names it also answers to). Events give
    their mode: "startup" (once per model variant), "reset" (each robot's episode start) or "interval"."""
    assert kind in KINDS, kind
    assert kind != "event" or mode in ("startup", "reset", "interval"), "events need a mode"

    def deco(obj):
        n = name or obj.__name__
        for k in (n, *aliases):
            if k in REGISTRY[kind]:
                raise ValueError(f"{kind} '{k}' registered twice")
            REGISTRY[kind][k] = obj
        obj.term_name = n
        obj.mode = mode
        return obj

    return deco


def available(kind: str) -> list[str]:
    return sorted({getattr(o, "term_name", k) for k, o in REGISTRY[kind].items()})


def lookup(kind: str, type_name: str, where: str):
    if type_name in CUSTOM:
        return CUSTOM[type_name]
    if type_name not in REGISTRY[kind]:
        own = f"; the task's own code: {', '.join(sorted(CUSTOM))}" if CUSTOM else ""
        raise TaskError(f"{where}: unknown {kind} type '{type_name}'. Available: {', '.join(available(kind))}{own}")
    return REGISTRY[kind][type_name]


def load_code(task: dict) -> dict[str, object]:
    """Imports the task's own Python files ("code", relative to the task file) and makes their public functions and
    classes available as blocks. A name that is already a built-in block is an error (rename it)."""
    import importlib.util
    import os
    import traceback

    CUSTOM.clear()
    files = task.get("code", [])
    if isinstance(files, str):
        files = [files]
    base = task.get("_dir") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))), "tasks")
    builtin = {k for kind in KINDS for k in REGISTRY[kind]}
    for k, f in enumerate(files):
        path = f if os.path.isabs(f) else os.path.join(base, f)
        if not os.path.exists(path):
            raise TaskError(f"code file {f} not found (looked in {base})")
        name = f"brt_task_code_{k}_{os.path.splitext(os.path.basename(path))[0]}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:  # (show where in the user's file)
            tb = traceback.extract_tb(e.__traceback__)
            line = next((f" line {fr.lineno}" for fr in reversed(tb) if fr.filename == path), "")
            raise TaskError(f"{os.path.basename(path)}{line}: {type(e).__name__}: {e}") from None
        for n, obj in vars(mod).items():
            if n.startswith("_") or not callable(obj) or getattr(obj, "__module__", None) != name:
                continue
            if n in builtin:
                raise TaskError(f"{os.path.basename(path)}: '{n}' is already a built-in block: give yours another name")
            if not hasattr(obj, "term_name"):
                obj.term_name = n
            CUSTOM[n] = obj
    return CUSTOM


def settings(cfg: dict) -> dict:
    """The settings passed to a building block (everything but the reserved keys)."""
    return {k: v for k, v in cfg.items() if k not in RESERVED}


def _check(obj, params: dict, leading: int, where: str):
    fn = obj.__init__ if inspect.isclass(obj) else obj
    ps = list(inspect.signature(fn).parameters.values())
    ps = ps[2 if inspect.isclass(obj) else leading:]  # class: (self, env); function: env (, ids / model)
    if any(p.kind is p.VAR_KEYWORD for p in ps):
        return
    names = [p.name for p in ps if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    unknown = [k for k in params if k not in names]
    if unknown:
        raise TaskError(f"{where}: unknown setting{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}"
                        f" (it takes: {', '.join(names) or 'no settings'})")
    missing = [p.name for p in ps if p.default is p.empty and p.name not in params
               and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if missing:
        raise TaskError(f"{where}: missing setting{'s' if len(missing) > 1 else ''} {', '.join(missing)}")


def _noop(ids):
    pass


class Term:
    """One configured term of a task: its key, its type, its settings and the building block bound to them.

    call(env, ...) evaluates it; reset(ids) tells a stateful block which robots start a new episode; impl is the
    block's instance for classes (commands and actions are used through it)."""

    def __init__(self, kind: str, key: str, cfg: dict | None, env, leading: int = 1):
        cfg = {} if cfg is None else cfg
        if not isinstance(cfg, dict):
            raise TaskError(f"{kind} '{key}': expected an object with settings, got {cfg!r}")
        self.kind, self.key, self.cfg = kind, key, cfg
        self.type = cfg.get("type", key)
        where = f"{kind} '{key}'" + (f" ({self.type})" if self.type != key else "")
        obj = lookup(kind, self.type, where)
        params = settings(cfg)
        _check(obj, params, leading, where)
        self.mode = cfg.get("mode") or getattr(obj, "mode", None)
        if kind == "event" and self.mode not in ("startup", "reset", "interval"):
            raise TaskError(f"{where}: an event needs \"mode\": \"startup\", \"reset\" or \"interval\"")
        self.where, self._obj, self._env, self._leading = where, obj, env, leading
        self._bind()

    def _bind(self):
        obj, params = self._obj, settings(self.cfg)
        if inspect.isclass(obj):
            try:
                self.impl = obj(self._env, **params)
            except TaskError as e:
                raise TaskError(f"{self.where}: {e}") from None
            self.call = self.impl
            self.reset = getattr(self.impl, "reset", _noop)
        else:
            self.impl = obj
            self.call = functools.partial(obj, **params)
            self.reset = _noop

    def rebuild(self):
        """After a setting changed (curriculum): the block bound to the new settings (a class starts afresh)."""
        _check(self._obj, settings(self.cfg), self._leading, self.where)
        self._bind()


def section(task: dict, name: str) -> list[tuple[str, dict]]:
    """A task section's terms in file order ((key, settings) pairs; plain values such as comments are skipped)."""
    return [(k, v) for k, v in task.get(name, {}).items() if isinstance(v, dict)]


from . import actions, commands, events, observations, rewards, terminations  # noqa: E402,F401  (fill the registry)
