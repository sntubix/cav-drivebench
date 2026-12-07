"""What a hand-in may use: one set of lists, the same on every machine.

The code gate (metadrive_starter.code_check, run by metadrive_starter.gates) reads a
hand-in's files against these lists and nothing installed, so a team's laptop and
grading agree, and the public gate teams run gives the hidden gate's answer.

A hand-in may use what computes and nothing that reaches the machine: files and the
file system; processes, threads, signals and exit hooks; the network; the terminal,
windows and devices; the interpreter's own machinery; and the simulator and the
parts of metadrive_starter that run or record a drive.

- STANDARD_LIBRARY is every module sys.stdlib_module_names lists on both supported
  Python versions, 3.10 and 3.11: 3.10 lacks tomllib, _tokenize and _typing, and
  3.11 lacks binhex, so none of the four is here. Each is decided in
  STANDARD_LIBRARY_ALLOWED or STANDARD_LIBRARY_REFUSED; a test fails when one is in
  neither, or in both. A module that computes but can also reach the machine is
  refused whole, and its comment says so, unless it is listed with the names it
  may not use (REFUSED_NAMES).
- DEPENDENCIES holds the import names of every distribution that uv.lock installs
  for the project's runtime dependencies (metadrive-simulator and pyyaml) on Linux
  and macOS under both versions. A distribution that installs on only one of them,
  such as exceptiongroup on 3.10 alone, is left out. A test fails when the lock
  file and this list disagree, so the list changes only on purpose. Each import
  name is decided in DEPENDENCIES_ALLOWED or DEPENDENCIES_REFUSED.
- PROJECT_NAMES lists, module by module, the metadrive_starter names a hand-in may
  use: the types its seams are handed and the pure helpers beside them. Any other
  part of metadrive_starter is refused.
- A team's own modules in submission/ are always allowed, read by the same rules.

What this does not stop: it is a static check of the source. It reads names, not
values, so code that reaches a refused object by a route the source does not name,
for example through an object an allowed function returns, or by building an
attribute's name from text when the object is not imported by name, gets past it.
Such code is still in the hand-in, where staff read it.
"""

from __future__ import annotations

SUPPORTED_PYTHON_VERSIONS = ("3.10", "3.11")

STANDARD_LIBRARY = frozenset(
    {
        "__future__", "_abc", "_aix_support", "_ast", "_asyncio", "_bisect", "_blake2",
        "_bootsubprocess", "_bz2", "_codecs", "_codecs_cn", "_codecs_hk",
        "_codecs_iso2022", "_codecs_jp", "_codecs_kr", "_codecs_tw", "_collections",
        "_collections_abc", "_compat_pickle", "_compression", "_contextvars", "_crypt",
        "_csv", "_ctypes", "_curses", "_curses_panel", "_datetime", "_dbm", "_decimal",
        "_elementtree", "_frozen_importlib", "_frozen_importlib_external", "_functools",
        "_gdbm", "_hashlib", "_heapq", "_imp", "_io", "_json", "_locale", "_lsprof",
        "_lzma", "_markupbase", "_md5", "_msi", "_multibytecodec", "_multiprocessing",
        "_opcode", "_operator", "_osx_support", "_overlapped", "_pickle", "_posixshmem",
        "_posixsubprocess", "_py_abc", "_pydecimal", "_pyio", "_queue", "_random",
        "_scproxy", "_sha1", "_sha256", "_sha3", "_sha512", "_signal", "_sitebuiltins",
        "_socket", "_sqlite3", "_sre", "_ssl", "_stat", "_statistics", "_string",
        "_strptime", "_struct", "_symtable", "_thread", "_threading_local", "_tkinter",
        "_tracemalloc", "_uuid", "_warnings", "_weakref", "_weakrefset", "_winapi",
        "_zoneinfo", "abc", "aifc", "antigravity", "argparse", "array", "ast",
        "asynchat", "asyncio", "asyncore", "atexit", "audioop", "base64", "bdb",
        "binascii", "bisect", "builtins", "bz2", "cProfile", "calendar", "cgi", "cgitb",
        "chunk", "cmath", "cmd", "code", "codecs", "codeop", "collections", "colorsys",
        "compileall", "concurrent", "configparser", "contextlib", "contextvars", "copy",
        "copyreg", "crypt", "csv", "ctypes", "curses", "dataclasses", "datetime", "dbm",
        "decimal", "difflib", "dis", "distutils", "doctest", "email", "encodings",
        "ensurepip", "enum", "errno", "faulthandler", "fcntl", "filecmp", "fileinput",
        "fnmatch", "fractions", "ftplib", "functools", "gc", "genericpath", "getopt",
        "getpass", "gettext", "glob", "graphlib", "grp", "gzip", "hashlib", "heapq",
        "hmac", "html", "http", "idlelib", "imaplib", "imghdr", "imp", "importlib",
        "inspect", "io", "ipaddress", "itertools", "json", "keyword", "lib2to3",
        "linecache", "locale", "logging", "lzma", "mailbox", "mailcap", "marshal",
        "math", "mimetypes", "mmap", "modulefinder", "msilib", "msvcrt",
        "multiprocessing", "netrc", "nis", "nntplib", "nt", "ntpath", "nturl2path",
        "numbers", "opcode", "operator", "optparse", "os", "ossaudiodev", "pathlib",
        "pdb", "pickle", "pickletools", "pipes", "pkgutil", "platform", "plistlib",
        "poplib", "posix", "posixpath", "pprint", "profile", "pstats", "pty", "pwd",
        "py_compile", "pyclbr", "pydoc", "pydoc_data", "pyexpat", "queue", "quopri",
        "random", "re", "readline", "reprlib", "resource", "rlcompleter", "runpy",
        "sched", "secrets", "select", "selectors", "shelve", "shlex", "shutil",
        "signal", "site", "smtpd", "smtplib", "sndhdr", "socket", "socketserver",
        "spwd", "sqlite3", "sre_compile", "sre_constants", "sre_parse", "ssl", "stat",
        "statistics", "string", "stringprep", "struct", "subprocess", "sunau",
        "symtable", "sys", "sysconfig", "syslog", "tabnanny", "tarfile", "telnetlib",
        "tempfile", "termios", "textwrap", "this", "threading", "time", "timeit",
        "tkinter", "token", "tokenize", "trace", "traceback", "tracemalloc", "tty",
        "turtle", "turtledemo", "types", "typing", "unicodedata", "unittest", "urllib",
        "uu", "uuid", "venv", "warnings", "wave", "weakref", "webbrowser", "winreg",
        "winsound", "wsgiref", "xdrlib", "xml", "xmlrpc", "zipapp", "zipfile",
        "zipimport", "zlib", "zoneinfo",
    }
)

DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "asttokens": ("asttokens",),
    "certifi": ("certifi",),
    "charset-normalizer": ("charset_normalizer",),
    "cloudpickle": ("cloudpickle",),
    "contourpy": ("contourpy",),
    "cycler": ("cycler",),
    "executing": ("executing",),
    "farama-notifications": ("farama_notifications",),
    "filelock": ("filelock",),
    "fonttools": ("fontTools",),
    "gymnasium": ("gymnasium",),
    "idna": ("idna",),
    "ipython": ("IPython",),
    "jedi": ("jedi",),
    "kiwisolver": ("kiwisolver",),
    "lxml": ("lxml",),
    "matplotlib": ("matplotlib", "mpl_toolkits", "pylab",),
    "matplotlib-inline": ("matplotlib_inline",),
    "mediapy": ("mediapy",),
    "metadrive-simulator": ("bridges", "metadrive",),
    "numpy": ("numpy",),
    "opencv-python": ("cv2",),
    "packaging": ("packaging",),
    "panda3d": ("direct", "panda3d", "panda3d_tools", "pandac",),
    "panda3d-gltf": ("gltf",),
    "panda3d-simplepbr": ("simplepbr",),
    "pandas": ("pandas",),
    "parso": ("parso",),
    "pexpect": ("pexpect",),
    "pillow": ("PIL",),
    "platformdirs": ("platformdirs",),
    "progressbar": ("progressbar",),
    "prompt-toolkit": ("prompt_toolkit",),
    "psutil": ("psutil",),
    "ptyprocess": ("ptyprocess",),
    "pure-eval": ("pure_eval",),
    "pygame": ("pygame",),
    "pygments": ("pygments",),
    "pyparsing": ("pyparsing",),
    "python-dateutil": ("dateutil",),
    "pyyaml": ("_yaml", "yaml",),
    "requests": ("requests",),
    "scipy": ("scipy",),
    "seaborn": ("seaborn",),
    "shapely": ("shapely",),
    "six": ("six",),
    "stack-data": ("stack_data",),
    "tqdm": ("tqdm",),
    "traitlets": ("traitlets",),
    "typing-extensions": ("typing_extensions",),
    "urllib3": ("urllib3",),
    "wcwidth": ("wcwidth",),
    "yapf": ("yapf", "yapf_third_party",),
}

# --- Why a module is refused -------------------------------------------------------
# Each reason completes "...imports X, which ...".

FILES = "reaches files or the file system"
PROCESSES = "starts or controls processes, threads, signals or exit hooks"
OPERATING_SYSTEM = "reaches files, processes and the environment"
NETWORK = "reaches the network"
TERMINAL = "reaches the terminal, a window or a device"
INTERPRETER = "reaches the interpreter's own machinery"
CODE_FROM_TEXT = "runs text or data as code"
PROCESS_SETTINGS = "changes settings the whole process shares"
CLOCK = "holds up the control loop"
DRIVE = "runs, renders or records the drive"
PRIVATE = "is the private part of a public module"
NOT_FOR_HAND_INS = "is not one of the metadrive_starter parts a hand-in may use"

# --- The standard library, module by module ------------------------------------------

# Pure computing: none of these reaches the machine by itself, less the names
# REFUSED_NAMES lists (io.open, time.sleep, logging.FileHandler, types.CodeType...).
STANDARD_LIBRARY_ALLOWED = frozenset(
    {
        "__future__", "abc", "array", "ast", "audioop", "base64", "binascii", "bisect",
        "cmath", "collections", "colorsys", "contextlib", "contextvars", "copy",
        "crypt", "csv", "dataclasses", "datetime", "decimal", "difflib", "enum",
        "errno", "fnmatch", "fractions", "functools", "getopt", "graphlib", "hashlib",
        "heapq", "hmac", "html", "io", "ipaddress", "itertools", "json", "keyword",
        "logging", "math", "numbers", "operator", "pprint", "queue", "quopri", "random",
        "re", "reprlib", "secrets", "shlex", "sre_compile", "sre_constants", "sre_parse",
        "statistics", "string", "stringprep", "struct", "textwrap", "this", "time",
        "token", "types", "typing", "unicodedata", "weakref", "xdrlib", "zlib",
    }
)

STANDARD_LIBRARY_REFUSED: dict[str, str] = {
    # Files and the file system. Mixed ones: codecs (codecs.open), tokenize
    # (tokenize.open), zoneinfo and gettext (read system files), stat (the file
    # system's modes).
    **dict.fromkeys(
        (
            "aifc", "bz2", "chunk", "codecs", "configparser", "dbm", "filecmp",
            "fileinput", "genericpath", "gettext", "glob", "gzip", "imghdr",
            "lib2to3", "linecache", "lzma", "mailbox", "mailcap",
            "mimetypes", "modulefinder", "msilib", "netrc", "ntpath", "nturl2path",
            "pathlib", "plistlib", "posixpath", "pyclbr", "shelve", "shutil",
            "sndhdr", "sqlite3", "stat", "sunau", "tabnanny", "tarfile", "tempfile",
            "tokenize", "uu", "wave", "zipapp", "zipfile", "zoneinfo",
        ),
        FILES,
    ),
    # Processes, threads, signals and exit hooks. Mixed: platform (asks the system, sometimes by a
    # subprocess), argparse and optparse (read the command line and can end the
    # process).
    **dict.fromkeys(
        (
            "argparse", "asyncio", "atexit", "concurrent", "distutils", "ensurepip",
            "fcntl", "grp", "mmap", "msvcrt", "multiprocessing", "optparse", "pipes", "platform", "posix", "pty", "pwd", "resource", "sched",
            "select", "selectors", "signal", "spwd", "subprocess", "syslog",
            "threading", "venv", "winreg",
        ),
        PROCESSES,
    ),
    # The network. Mixed: email (email.utils.make_msgid looks up the host name),
    # uuid (uuid1 reads the machine's network address), xml and pyexpat (parsers
    # that fetch files and URLs).
    **dict.fromkeys(
        (
            "antigravity", "asynchat", "asyncore", "cgi", "cgitb", "email", "ftplib",
            "http", "imaplib", "nis", "nntplib", "poplib", "pyexpat", "smtpd",
            "smtplib", "socket", "socketserver", "ssl", "telnetlib", "urllib",
            "uuid", "webbrowser", "wsgiref", "xml", "xmlrpc",
        ),
        NETWORK,
    ),
    # The terminal, windows and devices.
    **dict.fromkeys(
        (
            "cmd", "curses", "getpass", "idlelib", "ossaudiodev", "readline",
            "termios", "tkinter", "tty", "turtle", "turtledemo", "winsound",
        ),
        TERMINAL,
    ),
    # The interpreter's own machinery: modules, frames, the call stack, the import
    # system, memory, compiled code, the debugger and profilers. Mixed: traceback
    # (walks frames), copyreg (changes how every object is pickled).
    **dict.fromkeys(
        (
            "bdb", "builtins", "cProfile", "code", "codeop", "compileall", "copyreg",
            "ctypes", "dis", "encodings", "faulthandler", "gc", "imp", "importlib",
            "inspect", "marshal", "opcode", "pdb", "pkgutil", "profile", "pstats",
            "py_compile", "pydoc", "pydoc_data", "rlcompleter", "runpy", "site",
            "symtable", "sys", "sysconfig", "trace", "traceback", "tracemalloc",
            "zipimport",
        ),
        INTERPRETER,
    ),
    # Text or data run as code: unpickling calls what the data names; doctest,
    # timeit and unittest run code they are given.
    **dict.fromkeys(("doctest", "pickle", "pickletools", "timeit", "unittest"), CODE_FROM_TEXT),
    # Settings the whole process shares. Mixed: calendar (its locale calendars set
    # the process's locale), warnings (its filters apply to every module).
    **dict.fromkeys(("calendar", "locale", "warnings"), PROCESS_SETTINGS),
    # The operating system's whole interface: files, processes and the environment.
    **dict.fromkeys(("os", "posix", "nt"), OPERATING_SYSTEM),
}
# The private modules behind the public ones (_socket, _thread, _posixsubprocess...).
STANDARD_LIBRARY_REFUSED.update(
    {name: PRIVATE for name in STANDARD_LIBRARY if name.startswith("_") and name != "__future__"}
)

# --- What the lock file installs, import name by import name ---------------------------

DEPENDENCIES_ALLOWED = frozenset(
    {
        # Numbers, arrays, geometry and images. Their few names that reach files or
        # windows are refused one by one (REFUSED_NAMES).
        "numpy", "scipy", "shapely", "PIL",
        # Small pure helpers the plotting libraries bring.
        "contourpy", "cycler", "dateutil", "idna", "kiwisolver", "typing_extensions",
        "wcwidth",
    }
)

DEPENDENCIES_REFUSED: dict[str, str] = {
    # The simulator, its engine and the environment interface it implements.
    **dict.fromkeys(
        (
            "metadrive", "bridges", "panda3d", "direct", "pandac", "panda3d_tools",
            "gltf", "simplepbr", "gymnasium", "farama_notifications",
        ),
        DRIVE,
    ),
    # Windows, video, plotting and image files.
    **dict.fromkeys(
        (
            "pygame", "cv2", "matplotlib", "mpl_toolkits", "pylab", "matplotlib_inline",
            "seaborn", "mediapy", "fontTools", "pandas", "lxml", "filelock",
            "platformdirs", "parso", "traitlets", "yapf", "yapf_third_party",
            # Mixed: charset_normalizer.from_path and pyparsing's parse_file read files.
            "charset_normalizer", "pyparsing",
        ),
        FILES,
    ),
    # Interactive shells, terminals and processes.
    **dict.fromkeys(
        ("IPython", "prompt_toolkit", "jedi", "pexpect", "ptyprocess", "psutil", "tqdm", "progressbar"),
        PROCESSES,
    ),
    **dict.fromkeys(("requests", "urllib3", "certifi"), NETWORK),
    # Frames and the call stack (asttokens, executing, pure_eval and stack_data read
    # them), objects built from data (cloudpickle; yaml's full loader), modules loaded
    # by name (six.moves; pygments' plugins), and the interpreter's settings
    # (packaging.tags reads them).
    **dict.fromkeys(
        (
            "asttokens", "executing", "pure_eval", "stack_data", "cloudpickle", "six",
            "yaml", "_yaml", "pygments", "packaging",
        ),
        INTERPRETER,
    ),
}

# --- Names refused inside an allowed module --------------------------------------------
# A use of one of these, or of anything under it, is refused for the reason given.

REFUSED_NAMES: dict[str, str] = {
    **dict.fromkeys(
        (
            "numpy.save", "numpy.savez", "numpy.savez_compressed", "numpy.load",
            "numpy.loadtxt", "numpy.savetxt", "numpy.genfromtxt", "numpy.fromfile",
            "numpy.fromregex", "numpy.memmap", "numpy.lib.npyio", "numpy.lib.format",
            "numpy.testing.tempdir", "numpy.testing.temppath", "numpy.testing.memusage",
            "numpy.testing.jiffies", "numpy.rec.fromfile", "numpy.core",
            "scipy.io", "scipy.datasets", "scipy.misc", "scipy.odr",
            "scipy.sparse.save_npz", "scipy.sparse.load_npz",
            "PIL.Image.open", "PIL.Image.OPEN", "PIL.Image.SAVE", "PIL.Image.SAVE_ALL",
            "PIL.ImagePalette.load",
            "dateutil.tz", "dateutil.zoneinfo", "contextlib.chdir",
            "io.open", "io.open_code", "io.FileIO",
            # Its handlers and configuration write files or open sockets; basicConfig
            # writes to a file when given one, and sets up every module's logging.
            "logging.FileHandler", "logging.basicConfig", "logging.handlers", "logging.config",
            # contourpy's plotting helpers draw with matplotlib.
            "contourpy.util",
        ),
        FILES,
    ),
    **dict.fromkeys(
        (
            "numpy.ctypeslib", "scipy.LowLevelCallable", "PIL.Image.core",
            "logging.currentframe", "numpy.testing.break_cycles",
            "numpy.testing.assert_no_gc_cycles",
        ),
        INTERPRETER,
    ),
    # Threads, a C compiler run in a subprocess, exit hooks, and the test runners
    # numpy and scipy hold (numpy.test runs pytest).
    **dict.fromkeys(
        ("numpy.testing.run_threaded", "numpy.testing.extbuild", "numpy.distutils",
         "numpy.f2py", "weakref.finalize", "test"),
        PROCESSES,
    ),
    "time.sleep": CLOCK,
    **dict.fromkeys(("time.tzset", "time.clock_settime", "time.clock_settime_ns"), PROCESS_SETTINGS),
    # Text run as code: string annotations evaluated (get_type_hints, ForwardRef, and
    # singledispatch, which reads a function's annotations), an expression language,
    # format fields that hand back the objects they name, functions built from
    # compiled code, and code strings numpy's testing helpers run.
    **dict.fromkeys(
        (
            "typing.get_type_hints", "typing.ForwardRef", "typing_extensions.get_type_hints",
            "typing_extensions.ForwardRef", "typing_extensions.get_annotations",
            "typing_extensions.evaluate_forward_ref", "functools.singledispatch",
            "functools.singledispatchmethod", "PIL.ImageMath", "string.Formatter",
            "types.CodeType", "types.FunctionType", "types.LambdaType",
            "numpy.testing.measure", "numpy.testing.runstring", "numpy.testing.rundocs",
        ),
        CODE_FROM_TEXT,
    ),
}

# Of PIL, only the modules that work on images in memory; the rest read or write image
# files, fonts or palettes, or reach a window or device. A name here is a module of PIL.
PIL_MODULES = frozenset(
    {
        "Image", "ImageChops", "ImageColor", "ImageDraw", "ImageEnhance", "ImageFilter",
        "ImageMode", "ImageOps", "ImagePalette", "ImagePath", "ImageSequence", "ImageStat",
        "ImageTransform", "ExifTags", "features", "UnidentifiedImageError",
    }
)
PIL_OTHER_MODULES = "reads or writes image files, fonts or palettes, or reaches a window or device"
# Modules an allowed module holds under another name.
REFUSED_NAMES.update({"enum.bltns": INTERPRETER, "pyparsing.resources": INTERPRETER})

# Reached through an imported module, a name that is also a refused module's (json.codecs,
# dataclasses.sys) is refused: import what you need yourself. These are allowed although
# they share such a name, since they are functions, classes or a package's own module.
# A test lists every such name the allowed modules hold, so a new one is decided here.
NAMED_LIKE_A_REFUSED_MODULE = frozenset(
    {
        "datetime.time", "numpy.select", "numpy.trace", "numpy.linalg.trace",
        "numpy.ma.trace", "numpy.ma.core.trace", "numpy.matlib.select", "numpy.matlib.trace",
        "queue.time", "scipy.optimize.direct", "dateutil.utils.time",
        "dateutil.parser.isoparser.time", "PIL.features.codecs",
        "sre_compile.dis", "typing.io", "scipy.signal", "numpy.random", "random.random",
        "typing.re", "scipy.sparse.random", "numpy.random.random",
        "numpy.random.mtrand.random",
    }
)

# Names under which allowed modules hold another module, beside the modules' own
# names (np for numpy): reached through one, a name is judged as in that module, so
# numpy.ma.core.np.load is numpy.load. A test finds every module an allowed module
# holds and fails when one could be reached this way unjudged.
# A key is a name, or the end of a path when the name alone is too common.
MODULE_ALIASES: dict[str, str] = {
    "np": "numpy",
    **{
        name: f"PIL.{name}"
        for name in (
            "Image", "ExifTags", "ImageMode", "TiffTags", "ImageColor", "ImageFont",
            "ImageText", "ImageFilter", "ImageStat", "ImagePalette", "GimpGradientFile",
            "GimpPaletteFile", "PaletteFile",
        )
    },
    "Image.module": "PIL.Image",
    **{f"matlib.{name}": f"numpy.{name}" for name in ("core", "ctypeslib", "f2py", "lib", "rec", "testing")},
    "umath": "numpy._core.umath",
    "um": "numpy._core.umath",
    "mu": "numpy._core.multiarray",
    "ntypes": "numpy._core.numerictypes",
    "defmatrix.N": "numpy._core.numeric",
    "xpx": "scipy._lib.array_api_extra",
    "eim": "scipy._lib._elementwise_iterative_method",
    "tz": "dateutil.tz",
}

# Methods of an allowed package's objects that write a file or open a window (an
# array's tofile, dump and ctypes; an image's save and show). The gate cannot tell
# which object a name holds, so it refuses them on any object but the team's own
# (self, cls), and allows save, dump and tofile into an in-memory buffer
# (io.BytesIO or io.StringIO, made in the same function).
REFUSED_ATTRIBUTES: dict[str, str] = {
    "tofile": FILES,
    "dump": FILES,
    "save": FILES,
    "show": TERMINAL,
    "ctypes": INTERPRETER,
}

# Double-underscore and frame attributes that reach a module, a frame, a class's
# relatives or a function's globals, refused on any object, and as a name given to
# getattr. x.__class__ is allowed: it is type(x). x.__dict__ is allowed but on an
# imported module or name: it is vars(x).
REFUSED_DUNDERS = frozenset(
    {
        "__globals__", "__subclasses__", "__bases__", "__base__",
        "__mro__", "__builtins__", "__loader__", "__spec__", "__code__", "__closure__",
        "__func__", "__self__", "__getattribute__", "__getattr__", "__import__",
        "__reduce__", "__reduce_ex__", "__traceback__", "__objclass__", "__subclasshook__",
        "__init_subclass__", "__set_name__", "__file__", "__path__", "__cached__",
        "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "f_trace",
        "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
        "tb_frame", "tb_next",
    }
)

# Built-in names refused wherever they appear, each with why.
REFUSED_BUILTINS: dict[str, str] = {
    "open": FILES,
    "eval": CODE_FROM_TEXT,
    "exec": CODE_FROM_TEXT,
    "compile": CODE_FROM_TEXT,
    "__import__": "imports a module by a name worked out at run time",
    "globals": "reaches a module's globals",
    "breakpoint": "stops the run in a debugger",
    "exit": "ends the process",
    "quit": "ends the process",
    "input": "waits for the terminal",
    "help": "runs the interactive help, which starts a pager",
    "__builtins__": INTERPRETER,
    "__loader__": INTERPRETER,
    "__spec__": INTERPRETER,
    "locals": "reaches a module's globals when used at its top level",
}

# --- metadrive_starter: the types a seam is handed, and pure helpers ---------------------

_SCENE = ("LaneRelation", "LocalScene", "TrackedObject", "TrafficLightObservation")
_VALIDATOR = (
    "CommandDisposition", "CommandValidationDecision", "CommandValidationSettings",
    "LaneChangeClearanceDecision", "VLACommandValidator",
)
_ARBITRATION = (
    "ArbitrationDecision", "ArbitrationError", "ArbitrationOutcome", "ArbitrationRequest",
    "AssessmentArbiter", "DefaultArbiter", "ReviewDecision", "ReviewRequest",
    "arbitrate_assessment", "declined", "monotone_violations", "review_command",
    "review_violation",
)
_ASSESSMENT = (
    "HazardType", "HighLevelAction", "MODEL_ACTIONS", "RelativeLocation", "RiskLevel", "VLAAssessment",
    "VLAHazard", "VLA_ASSESSMENT_MAX_HAZARDS", "VLA_ASSESSMENT_MAX_TEXT_CHARACTERS",
    "vertex_vla_assessment_schema", "vla_assessment_json_schema",
)
_CONTRACTS = (
    "VLA_ASSESSMENT_MAX_HAZARDS", "VLA_ASSESSMENT_MAX_TEXT_CHARACTERS",
    "VLA_PROMPT_CONTRACT_VERSION",
)
_OBSERVATION = (
    "MODEL_ACTIONS", "ModelScene", "OUTPUT_CONTRACT", "Observation", "ObservationBuilder",
    "ObservationError", "ObservationRequest", "OutputContract", "OutputContractWarning",
    "RGBFrame", "SCENE_FIELDS", "VLA_PROMPT_CONTRACT_VERSION", "checked_observation",
    "describe_missing_contract", "missing_contract_lines",
)
_PROMPTING = (
    "DefaultObservationBuilder", "OUTPUT_CONTRACT", "PromptBuildError", "SCENE_FIELDS",
    "SIDE_LANE_AHEAD_M", "SIDE_LANE_REACH_M", "VLA_ASSESSMENT_MAX_HAZARDS",
    "VLA_ASSESSMENT_MAX_TEXT_CHARACTERS", "build_vla_prompt", "build_vla_scene_context",
    "withhold_scene",
)
_REQUEST_POLICY = (
    "DefaultRequestPolicy", "RequestDecision", "RequestPolicy", "RequestPolicyError",
    "RequestPolicySettings", "RequestTick", "decide_request", "request_violation",
)
_PROVIDER = ("ModelFailureCategory", "ModelProviderError", "ModelTimeoutError")
_COMMANDS = ("HighLevelAction", "MODEL_ACTIONS", "VLACommand")

PROJECT_NAMES: dict[str, tuple[str, ...]] = {
    "metadrive_starter.types": (
        "Action", "ControlCommand", "ControlTick", "EgoState", "Perception",
        "PerceptionFrame", "Plan", "Planner",
    ),
    # The settings dataclasses; never load_config, which reads files.
    "metadrive_starter.config": (
        "AppConfig", "CameraSettings", "ControllerSettings", "DisplaySettings",
        "ObservationSettings", "PIDSettings", "PerceptionSettings", "PlannerSettings",
        "RequestSceneFields", "SceneFieldSettings", "TeamSceneFields", "VLASettings",
    ),
    "metadrive_starter.perception": (*_SCENE, "TrafficLightState"),
    "metadrive_starter.perception.scene": _SCENE,
    "metadrive_starter.traffic_lights": ("TrafficLightState",),
    "metadrive_starter.safety": _VALIDATOR,
    "metadrive_starter.safety.command_validator": _VALIDATOR,
    # Assignment 2's hazard scoring, pure; never the event-log scan.
    "metadrive_starter.hazard_agreement": (
        "CHECKABLE_HAZARD_TYPES", "EvidenceClass", "HazardAgreement", "SceneHazard",
        "ScoredAssessment", "scene_hazards", "score_hazards",
    ),
    # The package holds the same names as its modules, less the prompt's two lane
    # distances, which only metadrive_starter.vla.prompting holds.
    "metadrive_starter.vla": tuple(
        sorted(
            {
                *_ARBITRATION, *_ASSESSMENT, *_CONTRACTS, *_OBSERVATION, *_PROMPTING,
                *_REQUEST_POLICY, *_PROVIDER, *_COMMANDS,
            }
            - {"SIDE_LANE_AHEAD_M", "SIDE_LANE_REACH_M"}
        )
    ),
    "metadrive_starter.vla.arbitration": _ARBITRATION,
    "metadrive_starter.vla.assessment": _ASSESSMENT,
    "metadrive_starter.vla.camera": ("RGBFrame",),
    "metadrive_starter.vla.commands": _COMMANDS,
    "metadrive_starter.vla.contracts": _CONTRACTS,
    "metadrive_starter.vla.observation": _OBSERVATION,
    "metadrive_starter.vla.prompting": _PROMPTING,
    "metadrive_starter.vla.provider": _PROVIDER,
    "metadrive_starter.vla.request_policy": _REQUEST_POLICY,
}

# Parts of metadrive_starter refused with a reason of their own; any other part not in
# PROJECT_NAMES is refused as NOT_FOR_HAND_INS.
PROJECT_REFUSED: dict[str, str] = {
    **dict.fromkeys(
        (
            "metadrive_starter.simulation", "metadrive_starter.env", "metadrive_starter.events",
            "metadrive_starter.replay", "metadrive_starter.episode_replay",
            "metadrive_starter.race", "metadrive_starter.race_cases", "metadrive_starter.gates",
            "metadrive_starter.release", "metadrive_starter.cli", "metadrive_starter.vla_runtime",
            "metadrive_starter.vla_control", "metadrive_starter.vla_probe",
            "metadrive_starter.submission", "metadrive_starter.request_timing",
            "metadrive_starter.recorded_probes", "metadrive_starter.code_check",
            "metadrive_starter.allowed_imports", "metadrive_starter.perception.lidar",
            "metadrive_starter.perception.oracle",
        ),
        DRIVE,
    ),
    **dict.fromkeys(
        (
            "metadrive_starter.vla.http_provider", "metadrive_starter.vla.vertex_provider",
            "metadrive_starter.vertex_capture", "metadrive_starter.cloud_preflight",
        ),
        NETWORK,
    ),
    **dict.fromkeys(
        ("metadrive_starter.vla.scheduler", "metadrive_starter.vla.pipeline"), PROCESSES
    ),
    **dict.fromkeys(
        ("metadrive_starter.vla.fixtures", "metadrive_starter.provider_fixture_capture"), FILES
    ),
}

# The team's own package, by its public name.
OWN_PACKAGE = "submission"
