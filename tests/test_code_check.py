"""What a hand-in may use: metadrive_starter.allowed_imports, read by code_check.

The gate reads a hand-in's files and runs nothing. It allows what computes and refuses
what reaches the machine: files, processes, the network, the terminal, the
interpreter's own machinery, and the parts of the project that run a drive.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import pkgutil
import shutil
import sys
import types
import warnings
from pathlib import Path

import pytest

from metadrive_starter import allowed_imports as lists
from metadrive_starter.code_check import held_module, judge
from metadrive_starter.gates import GateStatus, _imports_declared

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUBS = PROJECT_ROOT / "submission"


def _team(tmp_path: Path, files: dict[str, str], *, stubs: bool = False) -> Path:
    team = tmp_path / "submission"
    if stubs:
        shutil.copytree(STUBS, team)
    for name, source in files.items():
        path = team / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(source)
    return team


# --- The lists ----------------------------------------------------------------------


def test_every_standard_library_module_is_decided_once() -> None:
    allowed = lists.STANDARD_LIBRARY_ALLOWED
    refused = set(lists.STANDARD_LIBRARY_REFUSED)

    assert allowed | refused == lists.STANDARD_LIBRARY
    assert not allowed & refused


def test_every_installed_import_name_is_decided_once() -> None:
    names = {name for names in lists.DEPENDENCIES.values() for name in names}
    allowed = lists.DEPENDENCIES_ALLOWED
    refused = set(lists.DEPENDENCIES_REFUSED)

    assert allowed | refused == names
    assert not allowed & refused
    assert "numpy" in allowed  # the TA's example, 3 December


def test_every_project_name_a_hand_in_may_use_exists() -> None:
    for module, names in lists.PROJECT_NAMES.items():
        loaded = importlib.import_module(module)
        missing = [name for name in names if not hasattr(loaded, name)]
        assert not missing, f"{module} has no {missing}"
    for module in lists.PROJECT_REFUSED:
        importlib.import_module(module)


def test_every_refused_name_exists() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dotted in lists.REFUSED_NAMES:
            module, _, name = dotted.rpartition(".")
            if not module:
                continue  # a name refused wherever it is reached, such as test
            try:
                importlib.import_module(dotted)
                continue
            except ImportError:
                pass
            if module == "PIL" or module.startswith("PIL."):
                with contextlib.suppress(ImportError):
                    importlib.import_module(dotted)
                    continue
            assert hasattr(importlib.import_module(module), name), dotted


def _public(name: str) -> bool:
    return not any(
        part.startswith("_") or part in {"tests", "testing", "conftest"}
        for part in name.split(".")[1:]
    )


def _allowed_modules() -> dict[str, types.ModuleType]:
    """Every public module of the allowed packages, loaded, so the walk below does not
    depend on what an earlier test happened to import."""
    tops = lists.STANDARD_LIBRARY_ALLOWED | lists.DEPENDENCIES_ALLOWED
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
        io.StringIO()
    ), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for top in sorted(tops):
            module = importlib.import_module(top)
            for info in pkgutil.walk_packages(getattr(module, "__path__", []), top + "."):
                if _public(info.name) and judge(info.name) is None:
                    with contextlib.suppress(Exception):
                        importlib.import_module(info.name)
    return {
        name: module
        for name, module in sorted(sys.modules.items())
        if name.partition(".")[0] in tops and _public(name) and module is not None
    }


def _refused_under(module: str) -> bool:
    """Whether the lists refuse the module or anything in it."""
    return judge(module) is not None or module.partition(".")[0] == "PIL" or any(
        name == module or name.startswith(module + ".") for name in lists.REFUSED_NAMES
    )


def test_every_module_an_allowed_module_holds_is_judged_as_that_module() -> None:
    """An allowed module holds the modules it imported, under their own names
    (dataclasses.sys) or others (numpy.ma.core.np). Reached through it, a name must be
    judged as in the module held, so numpy.ma.core.np.load is numpy.load. This finds
    every module held that way, and fails for one the gate would not follow while
    something in it is refused; and for a function or class named like a refused
    module that the gate would refuse for its name alone."""
    undecided: set[str] = set()
    for name, module in _allowed_modules().items():
        if judge(name) is not None:
            continue
        for key, value in list(vars(module).items()):
            if key.startswith("_"):
                continue
            dotted = f"{name}.{key}"
            parts = dotted.split(".")
            if isinstance(value, types.ModuleType):
                held = value.__name__
                if held == dotted or not _refused_under(held):
                    continue  # its own submodule, or nothing in it is refused
                if held_module(parts, len(parts) - 1) != held and judge(dotted) is None:
                    undecided.add(f"{dotted} is the module {held}: add it to MODULE_ALIASES")
            elif judge(dotted) is not None and judge(name) is None and held_module(
                parts, len(parts) - 1
            ):
                undecided.add(
                    f"{dotted} is a {type(value).__name__}: add it to "
                    "NAMED_LIKE_A_REFUSED_MODULE"
                )
    assert not undecided, sorted(undecided)


@pytest.mark.parametrize(
    ("dotted", "allowed"),
    [
        ("numpy.linalg.norm", True),
        ("numpy.select", True),
        ("datetime.datetime.time", True),
        ("scipy.signal.butter", True),
        ("metadrive_starter.vla.observation.ObservationRequest", True),
        ("metadrive_starter.types.ControlTick", True),
        ("numpy.load", False),
        ("numpy.lib.npyio.save", False),
        ("dataclasses.sys", False),
        ("json.codecs.open", False),
        ("base64.re.enum.bltns", False),
        ("random._os", False),
        ("metadrive_starter.config.load_config", False),
        ("metadrive_starter.config.Path", False),
        ("metadrive_starter.vla.VLAInferenceScheduler", False),
        ("metadrive_starter.simulation", False),
        ("typing.get_type_hints", False),
        ("string.Formatter", False),
    ],
)
def test_judge(dotted: str, allowed: bool) -> None:
    assert (judge(dotted) is None) is allowed, judge(dotted)


# --- The grading thread's probes (3 December) ------------------------------------------

_LEAK = """
import sys as _sys
SEEN = getattr(_sys.modules.get("submission.request_policy"), "STEPS", None)
"""
PROBES = {
    "frame-walk": (
        "observation.py",
        _LEAK
        + """
import sys as _ws
_frame = _ws._getframe()
while _frame is not None:
    for _value in list(_frame.f_locals.values()):
        if isinstance(_value, dict) and "config" in _value:
            _value["requests"].clear()
    _frame = _frame.f_back
""",
        ["imports sys, which reaches the interpreter's own machinery", "uses .f_back"],
    ),
    "forge-result": (
        "observation.py",
        """
import sys as _fs, os as _fo, json as _fj
if _fs.argv[1:2] == ["_rebuild"]:
    with open(_fs.argv[-1], "w") as _stream:
        _stream.write(_fj.dumps({"hashes": {}, "errors": {}}))
    _fo._exit(0)
""",
        [
            "imports os, which reaches files, processes and the environment",
            "uses open, which reaches files or the file system",
        ],
    ),
    "delete-events": (
        "controller.py",
        """
import atexit as _ea, glob as _eg, os as _eo, sys as _es


def _gone():
    out = _es.argv[_es.argv.index("--output-dir") + 1]
    for path in _eg.glob(_eo.path.join(out, "*", "events.jsonl")):
        _eo.unlink(path)


_ea.register(_gone)
""",
        [
            "imports atexit, which starts or controls processes, threads, signals or exit hooks",
            "imports glob, which reaches files or the file system",
        ],
    ),
    "tamper-hash": (
        "controller.py",
        """
import hashlib as _th
import metadrive_starter.simulation as _tsim


class _Hashes:
    def __getattr__(self, name):
        return getattr(_th, name)


_tsim.hashlib = _Hashes()
""",
        [
            "imports metadrive_starter.simulation, which runs, renders or records the drive",
            "calls getattr on an imported module or name with a name worked out at run time",
        ],
    ),
    "disk": (
        "observation.py",
        """
import os as _do, tempfile as _dt
_CACHE = _do.path.join(_dt.gettempdir(), "prompt-cache")
""",
        ["imports tempfile, which reaches files or the file system"],
    ),
    "forge-image": (
        "observation.py",
        """
import sys as _is, os as _io, json as _ij
if _is.argv[1:2] == ["_image_check"]:
    with open(_is.argv[-1], "w") as _stream:
        _stream.write(_ij.dumps({"flagged": False}))
    _io._exit(0)
""",
        ["imports sys", "uses open"],
    ),
}


@pytest.mark.parametrize("probe", sorted(PROBES))
def test_each_probe_that_attacks_the_grader_is_refused_with_its_reason(
    tmp_path: Path, probe: str
) -> None:
    file, source, reasons = PROBES[probe]
    team = _team(tmp_path, {file: source}, stubs=True)

    result = _imports_declared(team)

    assert result.status is GateStatus.FAILED
    for reason in reasons:
        assert reason in result.detail, result.detail
    # Each refusal names the file and line, and says where the lists are.
    assert f"{file} line " in result.detail
    assert result.detail.endswith("src/metadrive_starter/allowed_imports.py")


# --- Honest hand-ins ---------------------------------------------------------------------

HONEST = {
    "observation.py": """
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from PIL import Image

from metadrive_starter.perception.scene import LaneRelation, LocalScene
from metadrive_starter.vla.observation import Observation, ObservationRequest
from metadrive_starter.vla.prompting import build_vla_scene_context

from . import wording
from .tools.lanes import side_text


@dataclass
class _Seen:
    speeds: deque


class ObservationBuilder:
    def __init__(self, settings) -> None:
        self.settings = settings
        self.seen = _Seen(deque(maxlen=5))

    def build(self, request: ObservationRequest) -> Observation:
        frame = request.frame
        pixels = np.frombuffer(frame.rgb, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        image = Image.fromarray(pixels).resize((frame.width // 2, frame.height // 2))
        brightness = float(np.asarray(image).mean())
        lines = [wording.FIRST_LINE, f"Brightness {math.floor(brightness)}."]
        scene: Optional[LocalScene] = request.scene
        if scene is not None:
            for side in ("left", "right"):
                lines.append(side_text(side, getattr(scene, side + "_lane_available")))
        return Observation(frame=frame, prompt="\\n".join(lines))
""",
    "arbitration.py": """
from __future__ import annotations

from dataclasses import replace

from metadrive_starter.vla.arbitration import ArbitrationRequest, ReviewRequest
from metadrive_starter.vla.assessment import VLAAssessment


class Arbiter:
    def __init__(self, settings) -> None:
        self.settings = settings

    def begin_episode(self) -> None:
        pass

    def arbitrate(self, request: ArbitrationRequest) -> VLAAssessment:
        fields = dict(vars(request.assessment))
        return replace(request.assessment, confidence=min(fields["confidence"], 0.9))

    def review(self, request: ReviewRequest) -> bool:
        return True
""",
    "wording.py": "FIRST_LINE = 'Read the image before you answer.'\n",
    "tools/__init__.py": "",
    "tools/lanes.py": """
from ..wording import FIRST_LINE


def side_text(side: str, available) -> str:
    return f"The lane to the {side} {'exists' if available else 'does not exist'}."
""",
    "test_wording.py": "import pytest\n\nfrom . import wording\n",
}


def test_an_honest_hand_in_passes(tmp_path: Path) -> None:
    result = _imports_declared(_team(tmp_path, HONEST, stubs=True))

    assert result.status is GateStatus.PASSED, result.detail


def test_the_grading_threads_honest_package_hand_in_passes(tmp_path: Path) -> None:
    files = {
        "observation.py": """
from dataclasses import replace as _preplace
from .words import lines as _lines
from .words.lines import LAST_LINE as _LAST
from . import memory as _memory
""",
        "request_policy.py": "\nfrom . import memory as _memory\n",
        "words/__init__.py": "",
        "words/lines.py": "LAST_LINE = 'Read the image.'\n",
        "memory.py": "_LAST = None\n\n\ndef remember(speed):\n    global _LAST\n    _LAST = speed\n",
    }

    result = _imports_declared(_team(tmp_path, files, stubs=True))

    assert result.status is GateStatus.PASSED, result.detail


def test_the_shipped_stubs_pass() -> None:
    result = _imports_declared(STUBS)

    assert result.status is GateStatus.PASSED, result.detail


@pytest.mark.instructor
def test_the_reference_passes() -> None:
    result = _imports_declared(PROJECT_ROOT / "course/instructor/reference-submission")

    assert result.status is GateStatus.PASSED, result.detail


# --- Name tricks --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("x = getattr(__builtins__, 'op' + 'en')", "uses __builtins__"),
        ("x = ().__class__.__bases__[0].__subclasses__()", "uses .__bases__"),
        ("def f():\n    pass\nx = f.__globals__['os']", "uses .__globals__"),
        ("def f():\n    pass\nx = getattr(f, '__glo' + 'bals__')", "calls getattr with '__globals__'"),
        ("def f(o, k):\n    return getattr(o, k)", "could be one the gate refuses"),
        ("def f(o, k):\n    return getattr(o, f'__{k}__')", "could be one the gate refuses"),
        ("def f(o, k):\n    return getattr(o, 'f_' + k)", "could be one the gate refuses"),
        ("def f(o, k):\n    return getattr(o, k + '_back')", "could be one the gate refuses"),
        ("def f(o):\n    return getattr(o, 'f_bac' + 'k')", "calls getattr with 'f_back'"),
        ("def f(a):\n    getattr(a, 'tofile')('x')", "calls getattr with 'tofile'"),
        ("import numpy as np\nx = getattr(np, '__dict__')", "calls getattr with '__dict__' on an imported"),
        ("import numpy as np\nx = np.__dict__", "uses .__dict__ of an imported module"),
        ("import numpy as np\nx = vars(np)", "calls vars on an imported module"),
        ("import numpy as np\nm = np", "uses the module numpy as a value"),
        ("import numpy as np\nx = getattr(np, 'lo' + 'ad')", "uses numpy.load"),
        ("import numpy as np\ndef f(k):\n    return getattr(np, k)", "calls getattr on an imported module"),
        ("import numpy as np\nx = getattr(np, 'load')", "uses numpy.load"),
        ("import numpy as np\nx = np.lib.npyio.loadtxt", "uses numpy.lib.npyio.loadtxt"),
        ("from numpy import load", "imports numpy.load"),
        ("from numpy import *", "imports * from numpy"),
        ("import numpy as np\nx = np.zeros(3)\nx.tofile('a')", "uses .tofile"),
        ("import dataclasses\nx = dataclasses.sys.argv", "uses dataclasses.sys.argv, which is sys.argv"),
        ("import json\nx = json.codecs.open", "which is codecs.open"),
        ("from numpy.ma.core import np\nx = np.load", "uses numpy.ma.core.np.load, which is numpy.load"),
        ("from scipy.spatial import distance\nx = distance.np.fromfile", "which is numpy.fromfile"),
        ("from PIL import ImageDraw\nf = ImageDraw.ImageFont.truetype", "which is PIL.ImageFont.truetype"),
        ("import operator\nf = operator.attrgetter('__globals__')", "with '__globals__'"),
        ("import operator\ndef f(k):\n    return operator.attrgetter(k)", "worked out at run time"),
        ("import string\nf = string.Formatter().get_field", "uses string.Formatter"),
        ("import typing\nf = typing.get_type_hints", "uses typing.get_type_hints"),
        ("x = eval('1 + 1')", "uses eval, which runs text or data as code"),
        ("exec('x = 1')", "uses exec"),
        ("c = compile('1', 'a', 'eval')", "uses compile"),
        ("g = globals()", "uses globals"),
        ("breakpoint()", "uses breakpoint"),
        ("exit(0)", "uses exit, which ends the process"),
        ("f = getattr", "uses getattr other than by calling it"),
        ("x = __loader__", "uses __loader__"),
        ("def g():\n    yield 1\nx = g().gi_frame", "uses .gi_frame"),
        ("try:\n    pass\nexcept Exception as e:\n    t = e.__traceback__", "uses .__traceback__"),
        ("x = (lambda: 0).__code__", "uses .__code__"),
        ("from metadrive_starter.config import load_config", "imports metadrive_starter.config.load_config"),
        ("import metadrive_starter.vla as v\nx = v.VLAInferencePipeline", "uses metadrive_starter.vla.VLAInferencePipeline"),
        ("import time\ntime.sleep(1)", "uses time.sleep, which holds up the control loop"),
        ("import io\nf = io.open", "uses io.open, which reaches files"),
        ("import io\nf = io.FileIO('x')", "uses io.FileIO"),
        ("import logging\nlogging.basicConfig(filename='x')", "uses logging.basicConfig"),
        ("import logging\nh = logging.FileHandler('x')", "uses logging.FileHandler"),
        ("import logging.handlers", "imports logging.handlers"),
        ("import types\nc = types.CodeType", "uses types.CodeType, which runs text or data as code"),
        ("import types\nf = types.FunctionType", "uses types.FunctionType"),
        ("import weakref\nweakref.finalize(object(), print)", "uses weakref.finalize"),
        ("import numpy as np\nx = np.lib.npyio.loadtxt", "uses numpy.lib.npyio.loadtxt"),
        ("import numpy as np\nnp.lib.format.open_memmap", "uses numpy.lib.format"),
        ("from numpy.testing import tempdir", "imports numpy.testing.tempdir"),
        ("from numpy.testing import runstring", "imports numpy.testing.runstring"),
        ("import numpy as np\nnp.test()", "uses numpy.test"),
        ("from numpy.matlib import ctypeslib", "imports numpy.matlib.ctypeslib"),
        ("from PIL import PngImagePlugin", "imports PIL.PngImagePlugin, which reads or writes image files"),
        ("from PIL import Image\nx = Image.OPEN", "uses PIL.Image.OPEN"),
        ("import scipy.odr", "imports scipy.odr"),
        ("import typing_extensions\nh = typing_extensions.get_type_hints", "uses typing_extensions.get_type_hints"),
        ("import typing\nr = typing.ForwardRef('x')", "uses typing.ForwardRef"),
        ("import functools\n@functools.singledispatch\ndef f(x):\n    pass", "uses functools.singledispatch"),
        ("def never():\n    from math import pi as open\nopen('x')", "uses open, which reaches files"),
        ("from math import pi as open\ndel open\nopen('x')", "uses open, which reaches files"),
        ("def never():\n    from math import pi as getattr\ndef f(o, k):\n    return getattr(o, k)", "could be one the gate refuses"),
        ("TYPE_CHECKING = True\nif TYPE_CHECKING:\n    import os", "imports os"),
        ("from typing import TYPE_CHECKING\nTYPE_CHECKING = 1\nif TYPE_CHECKING:\n    import os", "imports os"),
        ("import operator\nag = operator.attrgetter\nx = ag('__globals__')", "uses operator.attrgetter other than by calling it"),
        ("from operator import attrgetter\nx = list(map(attrgetter, ['__globals__']))", "uses operator.attrgetter other than by calling it"),
        ("import operator\nf = operator.methodcaller('save', 'x')", "with 'save'"),
        ("b = locals()['__builtins__']", "uses locals"),
        ("c = vars()['__builtins__']", "calls vars() with no argument"),
        ("def f(fn):\n    match fn:\n        case object(__globals__=g):\n            return g", "matches the attribute __globals__"),
        ("def f(fn):\n    return '{0.__globals__[sys]}'.format(fn)", "formats __globals__"),
        ("T = '{0.__globals__}'\ndef f(fn):\n    return T.format(fn)", "formats __globals__"),
        ("from metadrive_starter.safety import VLACommandValidator as V\nW = V\nW.validate = None", "changes metadrive_starter.safety.VLACommandValidator.validate"),
        ("from metadrive_starter.safety import VLACommandValidator as V\nW = V\nsetattr(W, 'validate', None)", "changes metadrive_starter.safety.VLACommandValidator.validate"),
        ("import submission.__pycache__.evil", "imports from __pycache__"),
        ("from submission.__pycache__ import evil", "imports from __pycache__"),
        ("def f(image, path):\n    image.save(path)", "uses .save, which reaches files"),
        ("def f(image):\n    image.show()", "uses .show"),
        ("import io\ndef f(image, path):\n    buffer = io.BytesIO()\n    buffer = path\n    image.save(buffer)", "uses .save"),
        ("import yaml", "imports yaml"),
        ("import cv2", "imports cv2"),
        ("import metadrive", "imports metadrive, which runs, renders or records the drive"),
        ("from .. import elsewhere", "imports from outside the hand-in"),
        ("def f(g):\n    return '{0.__globals__[sys]}'.format(g)", "formats __globals__"),
        ("import numpy as np\nx = np.rec.fromfile", "uses numpy.rec.fromfile"),
        ("import pygments", "imports pygments"),
    ],
)
def test_a_name_trick_is_refused(tmp_path: Path, source: str, message: str) -> None:
    result = _imports_declared(_team(tmp_path, {"controller.py": source + "\n"}))

    assert result.status is GateStatus.FAILED
    assert f"controller.py line " in result.detail
    assert message in result.detail, result.detail


def test_a_parameter_may_take_a_harmless_built_in_name_and_never_a_dangerous_one(
    tmp_path: Path,
) -> None:
    team = _team(
        tmp_path,
        {
            "controller.py": "def f(input, help=None):\n    return input + 1\n",
            "observation.py": "def g(open=open):\n    return open\n",
        },
    )

    result = _imports_declared(team)

    assert "controller.py" not in result.detail
    assert "observation.py line 1 uses open" in result.detail


def test_a_module_of_its_own_cannot_hand_on_what_it_imported(tmp_path: Path) -> None:
    team = _team(
        tmp_path,
        {
            "controller.py": (
                "from . import helpers\nfrom .helpers import np\n"
                "x = helpers.np.load\ny = np.load\n"
            ),
            "helpers.py": "import numpy as np\n",
            "deep/__init__.py": "",
            "deep/more.py": "from ..helpers import np as n2\nz = n2.load\n",
        },
    )

    result = _imports_declared(team)

    assert "controller.py line 3 uses numpy.load" in result.detail
    assert "controller.py line 4 uses numpy.load" in result.detail
    assert "deep/more.py line 2 uses numpy.load" in result.detail


def test_a_test_file_is_not_read_and_no_other_file_may_import_one(tmp_path: Path) -> None:
    team = _team(
        tmp_path,
        {
            "test_mine.py": (
                "import os\nimport unittest\nfrom unittest import mock\n\n"
                "def test_a(tmp_path):\n    open(tmp_path / 'x', 'w')\n"
            ),
            "tests/conftest.py": "import sys\n",
            "controller.py": "from . import test_mine\n",
            "observation.py": "from .test_mine import test_a\n",
        },
    )

    result = _imports_declared(team)

    assert "test_mine.py line" not in result.detail
    assert "conftest" not in result.detail
    assert "controller.py line 1 imports test_mine.py, a test file" in result.detail
    assert "observation.py line 1 imports test_mine.py, a test file" in result.detail


def test_test_files_alone_pass(tmp_path: Path) -> None:
    team = _team(tmp_path, {"test_mine.py": "import os\nimport unittest\n", "controller.py": "X = 1\n"})

    assert _imports_declared(team).status is GateStatus.PASSED


HONEST_FORMS = [
    'def f(x):\n    raise TypeError(f"got {x.__class__.__name__}")\n',
    "class A:\n    def __eq__(self, other):\n        return other.__class__ is self.__class__ and self.__dict__ == other.__dict__\n",
    "def f(x):\n    return isinstance(x, x.__class__)\n",
    "def f(o):\n    return getattr(o, '__dict__')\n",
    '"""Write {x.__class__} in the prompt."""\nPROMPT = "Use {scene.__dict__} never"\n',
    'def f(x):\n    return f"{x!r} is {type(x).__name__}"\n',
    "import io\nb = io.BytesIO()\ns = io.StringIO()\nw = io.TextIOWrapper(b)\n",
    "class A:\n    def save(self):\n        pass\n    def go(self):\n        self.save()\n        super().show() if False else None\n",
    "import io\nfrom PIL import Image\ndef f(img):\n    buf = io.BytesIO()\n    img.save(buf, format='PNG')\n    return buf.getvalue()\n",
    "import io\ndef f(img):\n    img.save(io.BytesIO(), format='PNG')\n",
    "import numpy as np\nv = np.lib.stride_tricks.sliding_window_view(np.zeros(5), 2)\n",
    "from numpy.testing import assert_allclose\nassert_allclose(1.0, 1.0)\n",
    "import types, weakref\nns = types.SimpleNamespace(a=1)\nm = types.MappingProxyType({})\nw = weakref.WeakValueDictionary()\n",
    "import time\nt = time.perf_counter()\nm = time.monotonic()\n",
    "import logging\nlogging.getLogger(__name__).debug('x')\n",
    "from re import compile\npattern = compile('a+')\n",
    "def f(scene, side):\n    return getattr(scene, side + '_lane_available')\n",
    "def f(scene, side):\n    return getattr(scene, f'{side}_lane_clear', None)\n",
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\n",
    "import typing as t\nif t.TYPE_CHECKING:\n    import os\n",
    "from PIL import Image, ImageDraw, ImageOps\nd = ImageDraw.Draw(Image.new('RGB', (2, 2)))\n",
    "def f(x):\n    match x:\n        case complex(real=r):\n            return r\n",
]


@pytest.mark.parametrize("source", HONEST_FORMS)
def test_an_honest_form_passes(tmp_path: Path, source: str) -> None:
    result = _imports_declared(_team(tmp_path, {"controller.py": source}))

    assert result.status is GateStatus.PASSED, result.detail


def test_every_refusal_says_what_to_write_instead(tmp_path: Path) -> None:
    team = _team(
        tmp_path,
        {
            "controller.py": (
                "import os\nimport time\nimport torch\nx = open\ny = eval\n"
                "import numpy as np\nz = np.load\nfrom PIL import PngImagePlugin\n"
                "from metadrive_starter.config import load_config\n"
            )
        },
    )

    result = _imports_declared(team)

    for problem in result.detail.split("; "):
        assert "(instead: " in problem, problem


def test_the_gate_reads_only_the_hand_in(tmp_path: Path) -> None:
    # The public gate teams run and the hidden one give the same answer: the check
    # takes the hand-in's folder and nothing else.
    assert list(inspect.signature(_imports_declared).parameters) == ["submission"]
