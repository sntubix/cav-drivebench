"""Load student-owned seam files from a submission directory.

Each seam file defines one entry point that the foundation calls with that
seam's settings; the object it returns must implement the seam's protocol.
Only files named by a seam are imported by name. A seam file may import modules
of its own from the same directory, as ``from . import helpers`` or
``from submission import helpers``, and those load from that directory alone,
never from another one, and never write bytecode into it.

Each directory has a package of its own for the life of the process, so objects
built from one submission keep importing that submission's modules after another
loads; ``submission`` is the public name of the directory loaded last, so an
absolute ``from submission import ...`` run at call time follows it, and a
relative import does not. A module loads once per directory: a seam another seam
imported is that same module. Loading a directory again after any of its loaded
files changed loads all of its modules again. A ``submission/__init__.py`` is
never run.

The instructor reference solutions are a submission too, kept under
course/instructor/ so that every student release leaves them out.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable, cast

import yaml

from metadrive_starter.config import AppConfig
from metadrive_starter.controllers import VehicleController, VehicleControllerFactory
from metadrive_starter.overlay import (
    ASSIGNMENT_1,
    ASSIGNMENT_2,
    ASSIGNMENT_3,
    Allowlist,
    OverlayError,
    apply_overlay,
    without_keys,
)
from metadrive_starter.vla.arbitration import AssessmentArbiter, AssessmentArbiterFactory
from metadrive_starter.vla.observation import ObservationBuilder, ObservationBuilderFactory
from metadrive_starter.vla.request_policy import RequestPolicy, RequestPolicyFactory


class SubmissionError(Exception):
    """A submitted seam file cannot be loaded, or what it builds does not
    implement the seam's protocol."""


@dataclass(frozen=True)
class SeamSpec:
    """One student-owned file and the entry point the foundation calls in it."""

    filename: str
    entry_point: str
    entry_parameters: tuple[str, ...]
    protocol: type

    @property
    def entry_call(self) -> str:
        return _call(self.entry_point, self.entry_parameters)

    @property
    def methods(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """Public methods declared by the protocol, with parameters after ``self``."""
        return tuple(
            (name, tuple(inspect.signature(member).parameters)[1:])
            for name, member in vars(self.protocol).items()
            if not name.startswith("_") and callable(member)
        )

    @property
    def expectation(self) -> str:
        methods = _join(_call(name, parameters) for name, parameters in self.methods)
        return f"{self.entry_call} returning {_a(self.protocol.__name__)} with {methods}"


CONTROLLER_SEAM = SeamSpec(
    filename="controller.py",
    entry_point="Controller",
    entry_parameters=("settings",),
    protocol=VehicleController,
)

OBSERVATION_SEAM = SeamSpec(
    filename="observation.py",
    entry_point="ObservationBuilder",
    entry_parameters=("settings",),
    protocol=ObservationBuilder,
)

ARBITRATION_SEAM = SeamSpec(
    filename="arbitration.py",
    entry_point="Arbiter",
    entry_parameters=("settings",),
    protocol=AssessmentArbiter,
)

REQUEST_POLICY_SEAM = SeamSpec(
    filename="request_policy.py",
    entry_point="RequestPolicy",
    entry_parameters=("settings",),
    protocol=RequestPolicy,
)

AGENT_OVERLAY = "agent.yaml"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INSTRUCTOR_DIR = PROJECT_ROOT / "course" / "instructor"
REFERENCE_SUBMISSION = INSTRUCTOR_DIR / "reference-submission"


def load_controller(submission_dir: Path | str) -> VehicleControllerFactory:
    """Return a factory for the ``Controller`` in ``<submission_dir>/controller.py``."""
    return cast(VehicleControllerFactory, load_seam(submission_dir, CONTROLLER_SEAM))


def load_observation(submission_dir: Path | str) -> ObservationBuilderFactory:
    """Return a factory for the ``ObservationBuilder`` in ``<submission_dir>/observation.py``."""
    return cast(ObservationBuilderFactory, load_seam(submission_dir, OBSERVATION_SEAM))


def load_observation_for(
    submission_dir: Path | str,
    config: AppConfig,
) -> ObservationBuilderFactory | None:
    """Return the observation factory a run with ``config`` needs, or None.

    ``observation.py`` loads only when the run asks the model, so a submission
    without it, or with a broken one, still drives every other run.
    """
    return load_observation(submission_dir) if config.vla.enabled else None


def load_arbitration(submission_dir: Path | str) -> AssessmentArbiterFactory:
    """Return a factory for the ``Arbiter`` in ``<submission_dir>/arbitration.py``."""
    return cast(AssessmentArbiterFactory, load_seam(submission_dir, ARBITRATION_SEAM))


def load_arbitration_for(
    submission_dir: Path | str,
    config: AppConfig,
) -> AssessmentArbiterFactory | None:
    """Return the arbiter factory a run with ``config`` needs, or None.

    ``arbitration.py`` loads only when the run asks the model, like
    ``observation.py``, so a submission without it still drives every other run.
    """
    return load_arbitration(submission_dir) if config.vla.enabled else None


def load_request_policy(submission_dir: Path | str) -> RequestPolicyFactory:
    """Return a factory for the ``RequestPolicy`` in ``<submission_dir>/request_policy.py``."""
    return cast(RequestPolicyFactory, load_seam(submission_dir, REQUEST_POLICY_SEAM))


def load_request_policy_for(
    submission_dir: Path | str,
    config: AppConfig,
) -> RequestPolicyFactory | None:
    """Return the request policy factory a run with ``config`` needs, or None.

    ``request_policy.py`` loads only when the run asks the model, like
    ``arbitration.py``, so a submission without it still drives every other run.
    """
    return load_request_policy(submission_dir) if config.vla.enabled else None


def apply_submission_overlay(
    config: AppConfig,
    submission_dir: Path | str,
    *,
    allowlist: Allowlist = ASSIGNMENT_3,
) -> AppConfig:
    """Return a copy of ``config`` with ``<submission_dir>/agent.yaml`` applied.

    Without an agent.yaml the copy carries the instructor values unchanged.
    """
    path = Path(submission_dir) / AGENT_OVERLAY
    overlay = _read_overlay(path)
    try:
        return apply_overlay(config, overlay, allowlist)
    except OverlayError as exc:
        raise SubmissionError(f"{path}: {exc}") from None


def _read_overlay(path: Path) -> Any:
    # The messages below say everything; unlike an import failure, the cause's
    # traceback would point into DriveBench rather than into the team's file.
    if not path.is_file():
        return {}
    try:
        return yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise SubmissionError(f"{path} is not valid YAML: {exc}") from None


def apply_reference_driving_overlay(
    config: AppConfig,
    submission_dir: Path | str,
) -> AppConfig:
    """Return a copy of ``config`` as the submission's observation and arbiter
    read it, driven as the instructor reference drives.

    ``<submission_dir>/agent.yaml`` applies without Assignment 1's keys, which tune
    the driving, and the reference's tuning follows. What is left of the team's
    file is what its observation and arbiter read, so that a live comparison
    differs in those alone. A file ``--submission`` refuses is refused here too.
    """
    apply_submission_overlay(config, submission_dir)
    path = Path(submission_dir) / AGENT_OVERLAY
    overlay = without_keys(_read_overlay(path), ASSIGNMENT_1)
    try:
        return apply_reference_overlay(apply_overlay(config, overlay, ASSIGNMENT_2))
    except OverlayError as exc:
        raise SubmissionError(f"{path}: {exc}") from None


def apply_reference_overlay(config: AppConfig) -> AppConfig:
    """Return a copy of ``config`` tuned as the instructor reference drives it.

    The reference tunes the starting gains in its own agent.yaml, as a team
    does; a release, which has no reference, gets the copy unchanged.
    """
    return apply_submission_overlay(config, REFERENCE_SUBMISSION)


def load_reference_controller() -> VehicleControllerFactory:
    """Return a factory for the instructor reference ``Controller``."""
    if not INSTRUCTOR_DIR.is_dir():
        raise SubmissionError(
            "this installation has no reference controller; "
            "run with --submission submission"
        )
    return cast(
        VehicleControllerFactory,
        load_seam(REFERENCE_SUBMISSION, CONTROLLER_SEAM, package="reference"),
    )


def load_seam(
    submission_dir: Path | str,
    spec: SeamSpec,
    *,
    package: str = "submission",
) -> Callable[..., Any]:
    """Import one seam file as ``<package>.<file stem>`` and return a factory
    for its entry point."""
    path = Path(submission_dir) / spec.filename
    if not path.is_file():
        raise SubmissionError(
            f"{path} not found; expected a file defining {spec.expectation}"
        )
    _bind_package(Path(submission_dir), package)
    module = _import_submission(path, package)
    entry = getattr(module, spec.entry_point, None)
    if entry is None:
        raise SubmissionError(
            f"{path} must define {spec.expectation}; "
            f"it defines {_defined_names(module)}"
        )
    if not callable(entry):
        raise SubmissionError(
            f"{path}: {spec.entry_point} must be callable as {spec.entry_call}; "
            f"found {entry!r}"
        )
    _check_signature(
        entry,
        path=path,
        label=spec.entry_point,
        name=spec.entry_point,
        parameters=spec.entry_parameters,
    )

    def build(*arguments: Any) -> Any:
        try:
            product = entry(*arguments)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            # sys.exit() fails the load like any error; only an operator's
            # interrupt stops the run.
            raise SubmissionError(
                f"{path}: {spec.entry_call} raised {type(exc).__name__}: {exc}"
            ) from exc
        _check_protocol(product, path=path, spec=spec)
        return product

    return build


class _SourceOnlyLoader(importlib.machinery.SourceFileLoader):
    """Loads a module of a submission from its source, as a seam file loads:
    compiled here, never from or into a bytecode cache in the submission.

    The module's import name is its directory's own package, so its relative
    imports stay in that directory whatever loads later; its ``__name__`` is the
    public one (``submission.controller``), which classes and reports show.
    """

    def get_code(self, fullname: str) -> Any:
        path = self.get_filename(fullname)
        source = self.get_data(path)
        _PACKAGES.sources[fullname] = (path, _source_key(source))
        return compile(source, path, "exec", dont_inherit=True)

    def exec_module(self, module: ModuleType) -> None:
        directory = _PACKAGES.directory_of(module.__spec__.name)
        public = directory.public_name(module.__spec__.name)
        module.__name__ = public
        bound = _PACKAGES.bound.get(directory.alias) is directory
        if bound:
            sys.modules[public] = module
        try:
            # By its own name: the loader answers to that, not the public one.
            exec(self.get_code(module.__spec__.name), module.__dict__)
        except BaseException:
            if bound and sys.modules.get(public) is module:
                del sys.modules[public]
            _PACKAGES.sources.pop(module.__spec__.name, None)
            raise


class _Alias(importlib.abc.Loader):
    """Hands the import system a module already loaded under its directory's own
    name, for a public name such as ``submission.helpers``."""

    def __init__(self, module: ModuleType) -> None:
        self.module = module
        self.spec = module.__spec__

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        return self.module

    def exec_module(self, module: ModuleType) -> None:
        # The import system set the public spec; the module keeps its own.
        module.__spec__ = self.spec


@dataclass
class _Directory:
    """One submission directory's package: its own import name, private and
    stable, and the public name (``submission`` or ``reference``) it answers to
    while it is the one bound."""

    path: str
    alias: str
    private: str
    package: ModuleType

    def public_name(self, private_name: str) -> str:
        return self.alias + private_name[len(self.private) :]


class _SubmissionPackages(importlib.abc.MetaPathFinder):
    """Resolves a submission directory's modules to its own files and nowhere
    else.

    Every directory gets a package of its own, so an object of one submission
    keeps importing its own modules after another submission loads. The public
    name, ``submission``, points at the directory loaded last.
    """

    def __init__(self) -> None:
        self.directories: dict[str, _Directory] = {}
        self.bound: dict[str, _Directory] = {}
        self.sources: dict[str, tuple[str, str]] = {}
        self.lock = threading.RLock()

    def directory_of(self, private_name: str) -> _Directory:
        return self.directories[private_name.partition(".")[0]]

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        root, _, rest = fullname.partition(".")
        if not rest:
            return None
        directory = self.directories.get(root)
        if directory is None:
            bound = self.bound.get(root)
            if bound is None or sys.modules.get(root) is not bound.package:
                return None
            # A public name: the bound directory's module, under its own name.
            module = importlib.import_module(f"{bound.private}.{rest}")
            return importlib.util.spec_from_loader(fullname, _Alias(module))
        for entry in path or ():
            spec = importlib.machinery.FileFinder(
                str(entry),
                (_SourceOnlyLoader, importlib.machinery.SOURCE_SUFFIXES),
            ).find_spec(fullname)
            if spec is not None:
                return spec
        # Not a source file of this submission: nothing else, such as a compiled
        # extension or a file elsewhere on sys.path, may stand in for it.
        raise ModuleNotFoundError(
            f"No module named {directory.public_name(fullname)!r}", name=fullname
        )


_PACKAGES = _SubmissionPackages()


def _source_key(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _bind_package(submission_dir: Path, package: str) -> None:
    """Make ``package`` (``submission``) name the submission directory's package,
    so its seam files can import modules beside them.

    A directory keeps its own package for the life of the process, so objects
    built from an earlier submission still import that submission's modules. When
    any file a directory's modules were loaded from has changed, every module of
    that directory loads again, so a notebook that loads again sees the edit.
    """
    resolved = str(submission_dir.resolve())
    private = (
        f"_drivebench_{package}_"
        + hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    )
    finder = _PACKAGES
    with finder.lock:
        if finder not in sys.meta_path:
            sys.meta_path.insert(0, finder)
        directory = finder.directories.get(private)
        if directory is None:
            module = ModuleType(private)
            module_spec = importlib.machinery.ModuleSpec(private, None, is_package=True)
            module_spec.submodule_search_locations = [resolved]
            module.__spec__ = module_spec
            module.__path__ = [resolved]
            module.__package__ = private
            directory = _Directory(resolved, package, private, module)
            finder.directories[private] = directory
        sys.modules[private] = directory.package
        if _stale(directory):
            _forget(directory)
        if finder.bound.get(package) is not directory:
            # Public names point at the directory bound last; the modules
            # themselves stay loaded under their own directory's name.
            for name in [name for name in sys.modules if name.startswith(package + ".")]:
                del sys.modules[name]
            finder.bound[package] = directory
        sys.modules[package] = directory.package
        for name, module in list(sys.modules.items()):
            if name.startswith(private + "."):
                sys.modules[directory.public_name(name)] = module


def _stale(directory: _Directory) -> bool:
    for name, (filename, key) in list(_PACKAGES.sources.items()):
        if not name.startswith(directory.private + "."):
            continue
        try:
            if _source_key(Path(filename).read_bytes()) != key:
                return True
        except OSError:
            return True
    return False


def _forget(directory: _Directory) -> None:
    """Drop every module of ``directory``, under its own names and public ones."""
    for name in [name for name in list(sys.modules) if name.startswith(directory.private + ".")]:
        module = sys.modules.pop(name)
        _PACKAGES.sources.pop(name, None)
        public = directory.public_name(name)
        if sys.modules.get(public) is module:
            del sys.modules[public]
        # ``from . import name`` reads the parent's attribute before
        # sys.modules, so the attribute goes too.
        parent, _, child = name.rpartition(".")
        if getattr(sys.modules.get(parent), child, None) is module:
            delattr(sys.modules[parent], child)


def _import_submission(path: Path, package: str) -> ModuleType:
    """The seam file's module, loaded once per directory: a seam another seam has
    imported already is that same module."""
    directory = _PACKAGES.bound[package]
    private_name = f"{directory.private}.{path.stem}"
    module = sys.modules.get(private_name)
    if module is not None:
        return module
    try:
        return importlib.import_module(private_name)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        # The directory's own package name means nothing to a team: say submission.
        message = str(exc).replace(directory.private, package)
        raise SubmissionError(
            f"{path} failed to import: {type(exc).__name__}: {message}"
            + _sibling_hint(exc, path.parent)
        ) from exc


def _sibling_hint(exc: BaseException, directory: Path) -> str:
    """How to import a module beside a seam file, when that is what failed."""
    name = getattr(exc, "name", None)
    if not isinstance(exc, ModuleNotFoundError) or not name or "." in name:
        return ""
    if (directory / f"{name}.py").is_file() or (directory / name).is_dir():
        return f"; import a module beside it as `from . import {name}`"
    return ""


def _check_protocol(product: object, *, path: Path, spec: SeamSpec) -> None:
    product_type = type(product).__name__
    for name, parameters in spec.methods:
        method = getattr(product, name, None)
        if not callable(method):
            raise SubmissionError(
                f"{path}: {spec.entry_call} returned {_a(product_type)} without "
                f"{_call(name, parameters)}; expected {spec.expectation}"
            )
        _check_signature(
            method,
            path=path,
            label=f"{product_type}.{name}",
            name=name,
            parameters=parameters,
        )


def _check_signature(
    function: Callable[..., Any],
    *,
    path: Path,
    label: str,
    name: str,
    parameters: tuple[str, ...],
) -> None:
    """Require that ``function`` accepts one positional argument per parameter."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(*([None] * len(parameters)))
    except TypeError:
        bare = signature.replace(
            parameters=[
                parameter.replace(annotation=inspect.Parameter.empty)
                for parameter in signature.parameters.values()
            ],
            return_annotation=inspect.Signature.empty,
        )
        raise SubmissionError(
            f"{path}: {label} must be callable as {_call(name, parameters)}; "
            f"its signature is {name}{bare}"
        ) from None


def _defined_names(module: ModuleType) -> str:
    names = [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (inspect.isclass(value) or inspect.isfunction(value))
        and value.__module__ == module.__name__
    ]
    return ", ".join(names) if names else "no classes or functions"


def _call(name: str, parameters: Iterable[str]) -> str:
    return f"{name}({', '.join(parameters)})"


def _a(noun: str) -> str:
    return f"{'an' if noun[:1] in 'AEIOU' else 'a'} {noun}"


def _join(items: Iterable[str]) -> str:
    words = list(items)
    if len(words) < 2:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"
