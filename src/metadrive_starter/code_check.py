"""Read a hand-in's Python files against ``metadrive_starter.allowed_imports``.

It parses every file and runs none, so it holds whether or not the files load. Every
file is read by the same rules, at any depth. A team's own test files (``test_*.py``,
``*_test.py``, ``conftest.py``) are not hand-in code: the gates never run them, so
they are not read, and no other file may import one. Code under ``if TYPE_CHECKING:``
never runs, so it is skipped, when that is typing's own flag and the file never sets
it.

It refuses:

- an import of a module the lists refuse, or that grading does not install, and any
  use of a refused name reached through an allowed module (``numpy.load``,
  ``dataclasses.sys``, ``numpy.ma.core.np.load``), including through a team's own
  module that imported it;
- the built-in names ``open``, ``eval``, ``exec``, ``compile``, ``__import__``,
  ``globals``, ``locals``, ``breakpoint``, ``exit``, ``quit``, ``input`` and ``help``,
  unless a top-level import of the file binds the name; ``vars()`` with no argument;
- an attribute that reaches a module, a frame, a class's relatives or a function's
  globals (``__globals__``, ``__subclasses__``, ``f_back`` and the rest of
  ``REFUSED_DUNDERS``), on any object, also as a ``match`` pattern's keyword;
  ``.__dict__`` of an imported module or name;
- an array's or image's ``tofile``, ``dump``, ``save``, ``show`` or ``ctypes``, but on
  the team's own object (``self``, ``cls``), or ``save``, ``dump`` or ``tofile`` into an
  ``io.BytesIO`` or ``io.StringIO`` made in the same function;
- a double-underscore attribute named in a string the code formats
  (``"{0.__globals__}".format(f)``);
- ``getattr``, ``setattr``, ``delattr`` and ``hasattr`` with an attribute name worked
  out at run time, when the object is an imported module or name, or when the name
  could be one the gate refuses; ``vars`` of an imported module;
  ``operator.attrgetter`` and ``methodcaller`` likewise; any of these used other than
  by a call;
- an imported module used as a value, an assignment to another module's attribute
  (also through a name that holds it), and ``import *``.

What it does not stop: it reads names, not values. Code that reaches a refused object
by a route its source does not name gets past it, and is still in the hand-in, where
staff read it.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

from metadrive_starter.allowed_imports import (
    CLOCK,
    CODE_FROM_TEXT,
    DEPENDENCIES,
    DEPENDENCIES_ALLOWED,
    DEPENDENCIES_REFUSED,
    DRIVE,
    FILES,
    INTERPRETER,
    MODULE_ALIASES,
    NAMED_LIKE_A_REFUSED_MODULE,
    NETWORK,
    NOT_FOR_HAND_INS,
    OPERATING_SYSTEM,
    OWN_PACKAGE,
    PIL_MODULES,
    PIL_OTHER_MODULES,
    PRIVATE,
    PROCESS_SETTINGS,
    PROCESSES,
    PROJECT_NAMES,
    PROJECT_REFUSED,
    REFUSED_ATTRIBUTES,
    REFUSED_BUILTINS,
    REFUSED_DUNDERS,
    REFUSED_NAMES,
    STANDARD_LIBRARY,
    STANDARD_LIBRARY_ALLOWED,
    STANDARD_LIBRARY_REFUSED,
    TERMINAL,
)

NOT_INSTALLED = "grading does not install"
PRIVATE_NAME = "is private to its module"
_ATTRIBUTE_FUNCTIONS = frozenset({"getattr", "setattr", "delattr", "hasattr"})
_NAME_GETTERS = frozenset({"operator.attrgetter", "operator.methodcaller"})
_BUFFERS = frozenset({"io.BytesIO", "io.StringIO"})
# Names a computed attribute name must never be able to equal.
_REFUSED_ATTRIBUTE_NAMES = frozenset({*REFUSED_DUNDERS, *REFUSED_ATTRIBUTES})

# What to write instead, by the reason a refusal gives.
_HINTS = {
    FILES: "keep the data you need in your code",
    OPERATING_SYSTEM: "use what your seams are handed",
    PROCESSES: "do the work inside the call your seam receives",
    NETWORK: "a hand-in reaches nothing but what its seams are handed",
    TERMINAL: "a hand-in has no terminal or window; return what you mean to say",
    INTERPRETER: "use what your seams are handed; type(x) and isinstance(x, T) give an "
    "object's type",
    CODE_FROM_TEXT: "write the code itself",
    PROCESS_SETTINGS: "leave the process's settings as they are",
    CLOCK: "a seam must return promptly, so never sleep; time.perf_counter and the "
    "other clock readings are allowed",
    DRIVE: "use the types your seams are handed",
    PRIVATE: "use the public module",
    PRIVATE_NAME: "use the module's public names",
    NOT_FOR_HAND_INS: "use a name listed under PROJECT_NAMES in "
    "src/metadrive_starter/allowed_imports.py",
    PIL_OTHER_MODULES: "work on the image in memory with PIL.Image, ImageDraw or "
    "ImageOps, and save it into an io.BytesIO",
    NOT_INSTALLED: "use numpy, scipy, shapely or PIL, or write it yourself",
    REFUSED_BUILTINS["__import__"]: "import what you need at the top of the file",
    REFUSED_BUILTINS["globals"]: "name what you need",
    REFUSED_BUILTINS["locals"]: "name what you need",
    REFUSED_BUILTINS["breakpoint"]: "debug on your own machine, then remove it",
    REFUSED_BUILTINS["exit"]: "return from the call, or raise an exception",
    REFUSED_BUILTINS["input"]: "a hand-in has no terminal; use what your seams are handed",
    REFUSED_BUILTINS["help"]: "read the documentation on your own machine",
}


def hint(reason: str) -> str:
    """What to write instead, for a reason judge gave."""
    for base, text in _HINTS.items():
        if reason == base or reason.endswith(f", which {base}"):
            return text
    return "see src/metadrive_starter/allowed_imports.py"
# A replacement field in a format string that reads an attribute: "{0.__globals__}".
_FORMAT_ATTRIBUTE = re.compile(r"\{[^{}]*?[.\[]\s*([A-Za-z_][A-Za-z0-9_]*)")
# Built-in names a file may take for its own, as a parameter or variable, and then use.
_HARMLESS_TO_NAME = frozenset({"input", "help", "exit", "quit"})
_KNOWN_TOP = frozenset(
    {*STANDARD_LIBRARY, *(name for names in DEPENDENCIES.values() for name in names)}
)


@dataclass(frozen=True)
class Finding:
    """One thing a hand-in may not do: where it is, and what to change."""

    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path} line {self.line} {self.message}"


def judge(dotted: str) -> str | None:
    """Why a hand-in may not use ``dotted`` (a module, or a name reached in one), or
    None when it may. A team's own package is never judged here."""
    return _judge(dotted.split("."), depth=0)


def _judge(parts: list[str], depth: int) -> str | None:
    top = parts[0]
    if top == OWN_PACKAGE:
        return None
    for start in range(len(parts)):
        for end in range(len(parts), start, -1):
            window = ".".join(parts[start:end])
            if window in REFUSED_NAMES:
                return REFUSED_NAMES[window]
    allowed_to = _allowed_prefix(parts)
    if isinstance(allowed_to, str):
        return allowed_to
    for index in range(max(allowed_to, 1), len(parts)):
        part = parts[index]
        if part.startswith("_"):
            return PRIVATE_NAME
        # A module held by another module under its own name or a known alias
        # (dataclasses.sys, numpy.ma.core.np): what is reached through it is judged
        # as in that module.
        module = held_module(parts, index)
        if module is None or _named_like_allowed(parts, index) or depth > 8:
            continue
        reached = [*module.split("."), *parts[index + 1 :]]
        if reached == parts:
            continue
        reason = _judge(reached, depth + 1)
        if reason is not None:
            return f"is {'.'.join(reached)}, which {reason}" if depth == 0 else reason
    return None


def held_module(parts: list[str], index: int) -> str | None:
    """The module ``parts[index]`` names when it is one a module holds: a module's own
    name (sys in dataclasses.sys), or an alias in MODULE_ALIASES (np)."""
    for start in range(index + 1):
        window = ".".join(parts[start : index + 1])
        if window in MODULE_ALIASES:
            return MODULE_ALIASES[window]
    part = parts[index]
    return part if part in _KNOWN_TOP else None


def _allowed_prefix(parts: list[str]) -> int | str:
    """How many leading parts the lists allow outright, or why the path is refused."""
    for end in range(len(parts), 0, -1):
        prefix = ".".join(parts[:end])
        if prefix in PROJECT_REFUSED:
            return PROJECT_REFUSED[prefix]
        if prefix in PROJECT_NAMES:
            if end == len(parts):
                return end
            if parts[end] in PROJECT_NAMES[prefix]:
                return end + 1
            return NOT_FOR_HAND_INS
    top = parts[0]
    if top == "metadrive_starter":
        return 1 if len(parts) == 1 else NOT_FOR_HAND_INS
    if top == "PIL" and len(parts) > 1 and parts[1] not in PIL_MODULES:
        return PIL_OTHER_MODULES
    if top in STANDARD_LIBRARY_REFUSED:
        return STANDARD_LIBRARY_REFUSED[top]
    if top in DEPENDENCIES_REFUSED:
        return DEPENDENCIES_REFUSED[top]
    if top in STANDARD_LIBRARY_ALLOWED or top in DEPENDENCIES_ALLOWED:
        return 1
    return NOT_INSTALLED


def _named_like_allowed(parts: list[str], index: int) -> bool:
    return any(
        ".".join(parts[start : index + 1]) in NAMED_LIKE_A_REFUSED_MODULE
        for start in range(index)
    )


# --- A hand-in's files ---------------------------------------------------------------
@dataclass(frozen=True)
class _External:
    """An imported module or name outside the hand-in."""

    dotted: str
    module: bool


@dataclass(frozen=True)
class _Own:
    """A module of the team's own, by its path below submission/ (dots, no suffix)."""

    key: str


_Target = _External | _Own | None


@dataclass
class _File:
    path: Path
    relative: str
    key: str
    package: tuple[str, ...]
    tree: ast.Module
    exports: dict[str, _Target]
    test: bool


def check_hand_in(
    submission: Path,
    files: Iterable[Path],
    *,
    is_test_file: Callable[[Path], bool],
    generated: Callable[[str], bool],
) -> list[str | Finding]:
    """Every finding in ``files`` of the hand-in at ``submission``, in file and line
    order, and a sentence for each file that cannot be read. ``generated`` says
    whether a folder name is one the hand-in's hash leaves out. Test files are parsed,
    so no other file may import one, and not read further."""
    problems: list[str | Finding] = []
    parsed: dict[str, _File] = {}
    for path in files:
        relative = path.relative_to(submission)
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except (SyntaxError, ValueError) as error:
            if not is_test_file(path):
                problems.append(f"{relative.as_posix()} cannot be read as Python: {error}")
            continue
        except OSError as error:
            problems.append(f"{relative.as_posix()} cannot be read: {error.strerror or error}")
            continue
        parts = relative.with_suffix("").parts
        package = parts[:-1]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        key = ".".join(parts)
        parsed[key] = _File(
            path, relative.as_posix(), key, tuple(package), tree, {}, is_test_file(path)
        )
    modules = frozenset(parsed)
    # A module may bind what another binds (from .helpers import np), so the names
    # are worked out again until none changes.
    for _ in range(len(parsed) + 1):
        changed = False
        for record in parsed.values():
            exports = _module_bindings(record, modules, parsed)
            changed |= exports != record.exports
            record.exports = exports
        if not changed:
            break
    for record in parsed.values():
        if record.test:
            continue
        reader = _Reader(record, modules, parsed, generated)
        reader.read()
        problems.extend(reader.findings)
    return problems


def _module_bindings(
    record: _File, modules: frozenset[str], parsed: dict[str, _File]
) -> dict[str, _Target]:
    """The names a module's top-level imports bind, for reaching them through it."""
    bindings: dict[str, _Target] = {}
    for node in record.tree.body:
        for name, target in _bound(node, record, modules, parsed):
            bindings[name] = target
    return bindings


def _bound(node, record, modules, parsed) -> Iterator[tuple[str, _Target]]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.partition(".")[0]
            if top == OWN_PACKAGE:
                inside = alias.name.split(".")[1:]
                if alias.asname:
                    yield alias.asname, _own_path(tuple(inside), modules)
                else:
                    yield top, _Own("")
            else:
                yield alias.asname or top, _External(alias.name if alias.asname else top, True)
    elif isinstance(node, ast.ImportFrom):
        base = _from_base(node, record)
        for alias in node.names:
            if alias.name == "*":
                continue
            name = alias.asname or alias.name
            if base is None:
                yield name, _External(f"{node.module}.{alias.name}", False)
            elif isinstance(base, tuple):
                yield name, _member(base, alias.name, modules, parsed)


def _from_base(node: ast.ImportFrom, record: _File) -> tuple[str, ...] | str | None:
    """The own package a from-import reads (a path below submission/), None for an
    external module, or why the import leaves the hand-in."""
    if node.level == 0:
        module = node.module or ""
        if module.partition(".")[0] != OWN_PACKAGE:
            return None
        return tuple(module.split(".")[1:])
    if node.level - 1 > len(record.package):
        return "outside"
    base = record.package[: len(record.package) - (node.level - 1)]
    return base + tuple(node.module.split(".") if node.module else ())


def _own_path(parts: tuple[str, ...], modules: frozenset[str]) -> _Target:
    key = ".".join(parts)
    return _Own(key) if key in modules or not parts else None


def _member(base, name, modules, parsed) -> _Target:
    """What ``from <own base> import name`` binds."""
    key = ".".join((*base, name))
    if key in modules:
        return _Own(key)
    owner = parsed.get(".".join(base))
    if owner is None:
        return None
    return owner.exports.get(name)


class _Reader:
    def __init__(self, record: _File, modules, parsed, generated) -> None:
        self.record = record
        self.generated = generated
        self.modules = modules
        self.parsed = parsed
        self.findings: list[Finding] = []
        self.bindings: dict[str, _Target] = {}
        # Names bound by an import already refused: their uses say nothing more.
        self._refused: set[str] = set()
        self._said: set[tuple[int, str]] = set()
        self._parents: dict[ast.AST, ast.AST] = {}
        # Built-in names this file takes for its own: by a top-level import never
        # deleted (from re import compile), or a harmless one as a parameter or
        # variable (input). Anything else leaves the built-in in reach.
        self._shadowed: set[str] = set()
        # The string constants the file formats ("...".format, a template's name).
        self._templates: set[int] = set()

    def say(self, node: ast.AST, message: str) -> None:
        line = getattr(node, "lineno", 0)
        if (line, message) not in self._said:
            self._said.add((line, message))
            self.findings.append(Finding(self.record.relative, line, message))

    def refuse(self, node: ast.AST, what: str, reason: str) -> None:
        if reason == NOT_INSTALLED:
            self.say(node, f"{what}, which {NOT_INSTALLED} (instead: {hint(reason)})")
        else:
            self.say(
                node,
                f"{what}, which {reason}, so a hand-in may not use it "
                f"(instead: {hint(reason)})",
            )

    def read(self) -> None:
        tree = self.record.tree
        flags = _type_checking_flags(tree)
        nodes = list(_runtime_nodes(tree, flags))
        for node in nodes:
            for child in ast.iter_child_nodes(node):
                self._parents[child] = node
        for node in nodes:
            for name, target in _bound(node, self.record, self.modules, self.parsed):
                self.bindings.setdefault(name, target)
        self._alias_assignments(nodes)
        deleted = {
            node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del)
        }
        top_level = {
            name
            for statement in tree.body
            if isinstance(statement, (ast.Import, ast.ImportFrom))
            for name, _ in _bound(statement, self.record, self.modules, self.parsed)
        }
        own_names = {
            node.id for node in nodes if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
        } | {node.arg for node in nodes if isinstance(node, ast.arg)}
        self._shadowed = (top_level - deleted) | (
            _HARMLESS_TO_NAME & own_names
        )
        self._find_templates(nodes)
        for node in sorted(
            (node for node in nodes if hasattr(node, "lineno")),
            key=lambda node: (node.lineno, node.col_offset),
        ):
            if isinstance(node, ast.Import):
                self._import(node)
            elif isinstance(node, ast.ImportFrom):
                self._import_from(node)
            elif isinstance(node, ast.Name):
                self._name(node)
            elif isinstance(node, ast.Attribute):
                self._attribute(node)
            elif isinstance(node, ast.Call):
                self._call(node)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in self._templates:
                    self._text(node)
            elif isinstance(node, ast.MatchClass):
                self._match_class(node)

    def _alias_assignments(self, nodes: list[ast.AST]) -> None:
        """A name assigned an imported name holds it: W = V makes W.x V's x."""
        for node in nodes:
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            resolved = self._expression_target(node.value)
            if isinstance(resolved, (_External, _Own)):
                self.bindings.setdefault(node.targets[0].id, resolved)

    def _find_templates(self, nodes: list[ast.AST]) -> None:
        names: set[str] = set()
        for node in nodes:
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"format", "format_map"}
            ):
                receiver = node.func.value
                if isinstance(receiver, ast.Constant):
                    self._templates.add(id(receiver))
                elif isinstance(receiver, ast.Name):
                    names.add(receiver.id)
                elif isinstance(receiver, ast.Attribute):
                    names.add(receiver.attr)
        for node in nodes:
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            for target in targets:
                name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
                if name in names:
                    for constant in ast.walk(value):
                        if isinstance(constant, ast.Constant):
                            self._templates.add(id(constant))

    # --- imports -------------------------------------------------------------------

    def _import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.partition(".")[0]
            if top == OWN_PACKAGE:
                self._own_import(node, tuple(alias.name.split(".")[1:]))
                continue
            if top in self.modules and top not in _KNOWN_TOP:
                self.say(
                    node,
                    f"imports {alias.name} by absolute name: import a module of your own "
                    f"as `from . import {top}`",
                )
                continue
            if self._judge_import(node, alias.name):
                self._refused.add(alias.asname or top)

    def _own_import(self, node: ast.AST, parts: tuple[str, ...]) -> None:
        """An import of the team's own: never into a folder the hand-in leaves out,
        and never of a test file."""
        hidden = [part for part in parts if part and self.generated(part)]
        if hidden:
            self.say(
                node,
                f"imports from {hidden[0]}, a folder the hand-in leaves out: keep "
                "your modules in folders of your own",
            )
            return
        for end in range(1, len(parts) + 1):
            record = self.parsed.get(".".join(parts[:end]))
            if record is not None and record.test:
                self.say(
                    node,
                    f"imports {record.relative}, a test file: the gate does not read test "
                    "files, so hand-in code may not import one (instead: move what you "
                    "need into a module of your own)",
                )
                return

    def _import_from(self, node: ast.ImportFrom) -> None:
        if any(alias.name == "*" for alias in node.names):
            source = "." * node.level + (node.module or "")
            self.say(node, f"imports * from {source}: name each thing you import")
        base = _from_base(node, self.record)
        if base == "outside":
            self.say(
                node,
                "imports from outside the hand-in: a relative import may only reach "
                "files in submission/",
            )
            return
        if isinstance(base, tuple):
            for alias in node.names:
                if alias.name != "*":
                    self._own_import(node, (*base, alias.name))
            if not node.names or all(alias.name == "*" for alias in node.names):
                self._own_import(node, base)
            return
        module = node.module or ""
        if self._judge_import(node, module):
            self._refused.update(alias.asname or alias.name for alias in node.names)
            return
        for alias in node.names:
            if alias.name != "*" and self._judge_use(
                node, f"{module}.{alias.name}", imported=True
            ):
                self._refused.add(alias.asname or alias.name)

    def _judge_import(self, node: ast.AST, name: str) -> bool:
        reason = judge(name)
        if reason is None:
            return False
        self.refuse(node, f"imports {name}", reason)
        return True

    def _judge_use(self, node: ast.AST, dotted: str, *, imported: bool = False) -> bool:
        reason = judge(dotted)
        if reason is None or reason == NOT_INSTALLED:
            return False
        self.refuse(node, f"{'imports' if imported else 'uses'} {dotted}", reason)
        return True

    # --- names ---------------------------------------------------------------------

    def _name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            return
        parent = self._parents.get(node)
        if node.id in REFUSED_BUILTINS and node.id not in self._shadowed:
            self.refuse(node, f"uses {node.id}", REFUSED_BUILTINS[node.id])
            return
        called = isinstance(parent, ast.Call) and parent.func is node
        if node.id in _ATTRIBUTE_FUNCTIONS | {"vars"} and node.id not in self._shadowed:
            if not called:
                self.say(
                    node,
                    f"uses {node.id} other than by calling it, so the gate cannot read "
                    f"its arguments (instead: call {node.id} where you need it)",
                )
            return
        target = self.bindings.get(node.id)
        if (
            isinstance(target, _External)
            and target.dotted in _NAME_GETTERS
            and not called
        ):
            self._getter_as_value(node, target.dotted)
            return
        is_base = isinstance(parent, ast.Attribute) and parent.value is node
        # getattr and vars on a module are judged as calls.
        is_subject = (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id in _ATTRIBUTE_FUNCTIONS | {"vars"}
            and bool(parent.args)
            and parent.args[0] is node
        )
        if not is_base and not is_subject and node.id not in self._refused and (
            (isinstance(target, _External) and target.module) or isinstance(target, _Own)
        ):
            what = target.dotted if isinstance(target, _External) else node.id
            self.say(
                node,
                f"uses the module {what} as a value (instead: use the names in it "
                f"directly, as {node.id}.name)",
            )

    def _getter_as_value(self, node: ast.AST, dotted: str) -> None:
        self.say(
            node,
            f"uses {dotted} other than by calling it, so the gate cannot read the names "
            f"it is given (instead: call {dotted} with the attribute names written out)",
        )

    def _attribute(self, node: ast.Attribute) -> None:
        if node.attr in REFUSED_DUNDERS:
            self.say(
                node,
                f"uses .{node.attr}, which reaches a module, frame, class or globals, "
                "so a hand-in may not use it (instead: use the object itself; "
                "type(x) and isinstance(x, T) give its type)",
            )
            return
        if node.attr == "__dict__" and self._reaches_import(node.value):
            self.say(
                node,
                "uses .__dict__ of an imported module or name, which reaches what that "
                "module imported (instead: use the names in it directly)",
            )
            return
        if node.attr in REFUSED_ATTRIBUTES and not self._own_or_buffer(node):
            self._method(node, node.attr)
            return
        parent = self._parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.value is node:
            return  # the whole chain is read once, from its outermost attribute
        chain = _chain(node)
        if chain is None:
            return
        root, attributes = chain
        resolved = self._resolve(self.bindings.get(root), attributes)
        if not isinstance(resolved, _External):
            return
        if root in self._refused:
            return
        if not isinstance(node.ctx, ast.Load):
            self.say(
                node,
                f"changes {resolved.dotted}, part of another module, and a hand-in may "
                "not change other modules (instead: keep your own value in your module)",
            )
            return
        called = isinstance(parent, ast.Call) and parent.func is node
        if resolved.dotted in _NAME_GETTERS and not called:
            self._getter_as_value(node, resolved.dotted)
            return
        self._judge_use(node, resolved.dotted)

    def _method(self, node: ast.AST, name: str) -> None:
        reason = REFUSED_ATTRIBUTES[name]
        way_out = (
            "on your own class, call it on self; for an image or array, write into an "
            "io.BytesIO made in the same function, as image.save(buffer, format=\"PNG\")"
            if name in {"save", "dump", "tofile"}
            else "call it only on your own class, through self"
        )
        self.say(
            node,
            f"uses .{name}, which {reason} on numpy's and PIL's objects; the gate "
            f"cannot tell which object this is, so it refuses it (instead: {way_out})",
        )

    def _own_or_buffer(self, node: ast.Attribute) -> bool:
        """Whether a refused method is the team's own (on self or cls), or writes into
        an in-memory buffer made in the same function."""
        receiver = node.value
        if isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}:
            return True
        if (
            isinstance(receiver, ast.Call)
            and isinstance(receiver.func, ast.Name)
            and receiver.func.id == "super"
        ):
            return True
        if node.attr not in {"save", "dump", "tofile"}:
            return False
        call = self._parents.get(node)
        if not (isinstance(call, ast.Call) and call.func is node and call.args):
            return False
        return self._is_buffer(call.args[0], call)

    def _is_buffer(self, argument: ast.expr, at: ast.AST) -> bool:
        if isinstance(argument, ast.Call):
            resolved = self._expression_target(argument.func)
            return isinstance(resolved, _External) and resolved.dotted in _BUFFERS
        if not isinstance(argument, ast.Name):
            return False
        scope = at
        while scope is not None and not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)
        ):
            scope = self._parents.get(scope)
        if scope is None:
            return False
        values = [
            node.value
            for node in ast.walk(scope)
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))
            and any(
                isinstance(target, ast.Name) and target.id == argument.id
                for target in (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
            )
        ]
        bound_otherwise = any(
            isinstance(node, ast.arg) and node.arg == argument.id for node in ast.walk(scope)
        ) or any(
            isinstance(node, (ast.For, ast.With, ast.comprehension))
            and any(
                isinstance(name, ast.Name) and name.id == argument.id
                for name in ast.walk(node.target if not isinstance(node, ast.With) else node)
                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
            )
            for node in ast.walk(scope)
        )
        return (
            bool(values)
            and not bound_otherwise
            and all(value is not None and self._is_buffer(value, value) for value in values)
        )

    def _resolve(self, target: _Target, attributes: list[str]) -> _Target | str:
        """The module or name an attribute chain reaches, through a team's own modules."""
        for index, attribute in enumerate(attributes):
            if isinstance(target, _External):
                return _External(".".join((target.dotted, *attributes[index:])), False)
            if not isinstance(target, _Own):
                return None
            key = f"{target.key}.{attribute}" if target.key else attribute
            if key in self.modules:
                target = _Own(key)
                continue
            owner = self.parsed.get(target.key)
            target = None if owner is None else owner.exports.get(attribute)
        return target

    def _text(self, node: ast.Constant) -> None:
        for match in _FORMAT_ATTRIBUTE.finditer(node.value):
            if match.group(1) in REFUSED_DUNDERS:
                self.say(
                    node,
                    f"formats {match.group(1)} in a string, which reaches a module, frame, "
                    "class or globals, so a hand-in may not use it (instead: format the "
                    "values themselves)",
                )
                return

    def _match_class(self, node: ast.MatchClass) -> None:
        for name in node.kwd_attrs:
            if name in _REFUSED_ATTRIBUTE_NAMES:
                self.say(
                    node,
                    f"matches the attribute {name}, which reaches a module, frame, class, "
                    "globals or a file, so a hand-in may not use it",
                )

    # --- calls ---------------------------------------------------------------------

    def _call(self, node: ast.Call) -> None:
        function = node.func
        if isinstance(function, ast.Name) and function.id not in self._shadowed:
            if function.id in _ATTRIBUTE_FUNCTIONS:
                self._attribute_call(node, function.id)
                return
            if function.id == "vars":
                if not node.args:
                    self.say(
                        node,
                        "calls vars() with no argument, which reaches a module's globals "
                        "at its top level (instead: name what you need)",
                    )
                elif self._reaches_import(node.args[0]):
                    self.say(
                        node,
                        "calls vars on an imported module or name (instead: use the names "
                        "in it directly)",
                    )
                return
        resolved = self._expression_target(function)
        if isinstance(resolved, _External) and resolved.dotted in _NAME_GETTERS:
            caller = resolved.dotted.endswith("caller")
            for argument in node.args[: 1 if caller else None]:
                name = _literal(argument)
                if name is None:
                    self.say(
                        node,
                        f"calls {resolved.dotted} with a name worked out at run time "
                        "(instead: write the attribute name out)",
                    )
                elif any(part in _REFUSED_ATTRIBUTE_NAMES for part in name.split(".")):
                    self.say(
                        node,
                        f"calls {resolved.dotted} with {name!r}, which reaches a module, "
                        "frame, class, globals or a file, so a hand-in may not use it",
                    )

    def _attribute_call(self, node: ast.Call, function: str) -> None:
        if len(node.args) < 2:
            return
        subject, name_node = node.args[0], node.args[1]
        name = _folded(name_node)
        own = isinstance(subject, ast.Name) and subject.id in {"self", "cls"}
        if name is not None:
            if name in REFUSED_DUNDERS or (name in REFUSED_ATTRIBUTES and not own):
                self.say(
                    node,
                    f"calls {function} with {name!r}, which reaches a module, frame, "
                    "class, globals or a file, so a hand-in may not use it (instead: "
                    "use the object itself)",
                )
                return
            if name == "__dict__" and self._reaches_import(subject):
                self.say(
                    node,
                    f"calls {function} with '__dict__' on an imported module or name "
                    "(instead: use the names in it directly)",
                )
                return
            resolved = self._expression_target(subject)
            if isinstance(resolved, _External):
                if function in {"setattr", "delattr"}:
                    self.say(
                        node,
                        f"changes {resolved.dotted}.{name}, part of another module, and a "
                        "hand-in may not change other modules",
                    )
                else:
                    self._judge_use(node, f"{resolved.dotted}.{name}")
            return
        if self._reaches_import(subject):
            self.say(
                node,
                f"calls {function} on an imported module or name with a name worked out "
                "at run time (instead: write the attribute name out)",
            )
        elif _could_be_refused(name_node):
            self.say(
                node,
                f"calls {function} with a name worked out at run time that could be one "
                "the gate refuses, such as a double-underscore or frame attribute "
                "(instead: write the attribute name out, or build it from text that "
                "rules those out, as side + \"_lane_available\")",
            )

    def _expression_target(self, node: ast.expr) -> _Target | str:
        chain = _chain(node) if isinstance(node, ast.Attribute) else None
        if isinstance(node, ast.Name):
            chain = (node.id, [])
        if chain is None:
            return None
        root, attributes = chain
        return self._resolve(self.bindings.get(root), attributes)

    def _reaches_import(self, node: ast.expr) -> bool:
        while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
            node = node.func if isinstance(node, ast.Call) else node.value
        return isinstance(node, ast.Name) and isinstance(
            self.bindings.get(node.id), (_External, _Own)
        )


def _chain(node: ast.Attribute) -> tuple[str, list[str]] | None:
    attributes: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        attributes.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return current.id, attributes[::-1]


def _literal(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _folded(node: ast.expr) -> str | None:
    """A name written out, or built from text alone ("f_bac" + "k")."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _folded(node.left), _folded(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr) and all(
        isinstance(value, ast.Constant) for value in node.values
    ):
        return "".join(str(value.value) for value in node.values)
    return None


def _could_be_refused(node: ast.expr) -> bool:
    """Whether a name built at run time could be one the gate refuses: any
    double-underscore name, or a refused frame or method name, given the text it is
    known to start and end with."""
    first, last = _ends(node)
    prefix, suffix = first or "", last or ""
    # A double-underscore name starts and ends with "__".
    starts_like_one = prefix[:2] == "__"[: len(prefix[:2])]
    ends_like_one = not suffix or suffix[-2:] == "__"[-len(suffix[-2:]) :]
    if starts_like_one and ends_like_one:
        return True
    return any(
        name.startswith(prefix) and name.endswith(suffix) for name in _REFUSED_ATTRIBUTE_NAMES
    )


def _ends(node: ast.expr) -> tuple[str | None, str | None]:
    """The text a name built at run time is known to start and end with."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, node.value
    if isinstance(node, ast.JoinedStr) and node.values:
        first, last = node.values[0], node.values[-1]
        return (
            first.value if isinstance(first, ast.Constant) else None,
            last.value if isinstance(last, ast.Constant) else None,
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _ends(node.left)[0], _ends(node.right)[1]
    return None, None


def _type_checking_flags(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """The names that are typing's own TYPE_CHECKING, and the names of typing itself,
    in a file that never sets either: only then is an if TYPE_CHECKING: block one
    that never runs."""
    stored = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
    } | {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)} | {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    flags: dict[str, bool] = {}
    modules: dict[str, bool] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                name = alias.asname or alias.name
                typing_flag = node.module in {"typing", "typing_extensions"} and (
                    alias.name == "TYPE_CHECKING"
                )
                flags[name] = flags.get(name, True) and typing_flag
                modules[name] = False
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.partition(".")[0]
                is_typing = alias.name in {"typing", "typing_extensions"}
                modules[name] = modules.get(name, True) and is_typing
                flags[name] = False
    return (
        frozenset(name for name, ok in flags.items() if ok and name not in stored),
        frozenset(name for name, ok in modules.items() if ok and name not in stored),
    )


def _runtime_nodes(
    tree: ast.AST, flags: tuple[frozenset[str], frozenset[str]]
) -> Iterator[ast.AST]:
    pending = [tree]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, ast.If) and _is_type_checking(node.test, flags):
            pending.extend(node.orelse)
        else:
            pending.extend(ast.iter_child_nodes(node))


def _is_type_checking(test: ast.expr, flags: tuple[frozenset[str], frozenset[str]]) -> bool:
    names, modules = flags
    return (isinstance(test, ast.Name) and test.id in names) or (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id in modules
    )
