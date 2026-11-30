"""Resource limits for code the agents run (execution.py), per command.

A limit is resolved key by key, the first of these that sets it winning:

    --code-* flags                          this command only
    conjectures/NAME/.proofs-local.json     this conjecture on this machine
    conjectures/NAME/limits.json            the same, its older name
    <workspace>/.proofs-local.json          this machine
    DEFAULTS                                built in

Every file is gitignored: limits describe the machine a run is on, not
the conjecture, so they are never shared. Each is a JSON object holding
only the keys it overrides, named the way config.py names its keys (the
.proofs-local.json files also hold the run's settings,
workspace/settings.py, under their own run.*, tools.* and llm.* keys):

    {"code.memory": "32G", "code.loops": 4}

so the per-conjecture file starts empty and stays small, and a change to
the workspace file reaches every conjecture that does not override it.
proofs init writes the workspace file with every key at its DEFAULTS
value, so the machine's limits are there to edit from the start.

The keys:

    code.timeout        seconds one execution may run (wall clock)
    code.memory         memory one execution may hold (PSS, all its processes)
    code.loops          how many loops of one command may run code: proofs
                        run takes min(code.loops, --parallel) coding loops,
                        verify and repair min(code.loops, their parallel
                        verifiers). Per command: two commands running at once
                        each take their own
    code.threads        threads one execution is told to use (OMP, BLAS, Sage)
    code.max_tasks      processes and threads one execution may have at once:
                        a guard against a runaway fork, not a parallelism
                        allowance; it counts threads, so it must sit above
                        code.threads
    code.output_cap     bytes of stdout plus stderr one execution may write
    code.reserve_memory memory for proofs itself, inside the command's
                        memory cap (total_memory)

Sizes take a K, M, G or T suffix (powers of 1024) or a bare byte count.

"Per execution" is per script run: one call of the run_code tool is one
fresh process tree, killed when it passes any of its limits. code.memory
is the memory the script's processes hold (execution.py's watchdog); the
files it writes to its private /tmp are capped separately at the same size
(sandbox.inner_argv). Nothing here is machine-wide: whether the commands
running at once fit in this machine's memory is for the person starting
them to judge. Each command is capped as a whole at total_memory (the
systemd scope, sandbox.relaunch), so one that runs away is stopped without
taking down anything outside it.

This module is standalone: it imports nothing from this package.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

LOCAL_FILENAME = ".proofs-local.json"     # at the workspace root, and in a conjecture directory
CONJECTURE_FILENAME = "limits.json"       # in a conjecture directory

DEFAULTS: Dict[str, Any] = {
    "code.timeout": 600,
    "code.memory": "8G",
    "code.loops": 1,
    "code.threads": 1,
    "code.max_tasks": 32,
    "code.output_cap": "1M",
    "code.reserve_memory": "4G",
}
SIZE_KEYS = frozenset({"code.memory", "code.output_cap", "code.reserve_memory"})
KEYS = tuple(DEFAULTS)

_SIZE_RE = re.compile(r"\s*(\d+)\s*([KMGT]?)i?B?\s*\Z", re.IGNORECASE)
_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


class LimitsError(Exception):
    """A limits file is unreadable, or a value is not usable."""


def parse_size(value: Any) -> int:
    """value as a byte count: an int, or a string like "8G"."""
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not a size")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{value!r} is not a positive size")
        return value
    m = _SIZE_RE.match(str(value))
    if not m or int(m.group(1)) <= 0:
        raise ValueError(
            f"{value!r} is not a size: use a byte count or a number with "
            f"a K, M, G or T suffix (8G)"
        )
    return int(m.group(1)) * _UNITS[m.group(2).upper()]


def format_size(n: int) -> str:
    """n bytes the way a limits file writes it: the largest exact unit."""
    for unit in ("T", "G", "M", "K"):
        if n % _UNITS[unit] == 0:
            return f"{n // _UNITS[unit]}{unit}"
    return str(n)


def human_size(n: int) -> str:
    """n bytes for a person to read: one decimal in the largest unit that
    keeps the number at least 1 (8.0G, 301.3M)."""
    for unit in ("T", "G", "M", "K"):
        if n >= _UNITS[unit]:
            return f"{n / _UNITS[unit]:.1f}{unit}"
    return f"{n}B"


def _parse(key: str, value: Any) -> int:
    if key in SIZE_KEYS:
        return parse_size(value)
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{key} must be a positive integer, not {value!r}")
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"{key} must be a positive integer, not {value!r}") from None
    if n <= 0:
        raise ValueError(f"{key} must be a positive integer, not {value!r}")
    return n


@dataclass(frozen=True)
class Limits:
    timeout: int
    memory: int
    loops: int
    threads: int
    max_tasks: int
    output_cap: int
    reserve_memory: int
    # key -> where its value came from: "default", a file path, or "flag".
    sources: Mapping[str, str]

    def value(self, key: str) -> int:
        return getattr(self, key.split(".", 1)[1])

    def describe(self) -> str:
        """One line per key: its value and where it came from."""
        lines = []
        for key in KEYS:
            v = self.value(key)
            shown = format_size(v) if key in SIZE_KEYS else str(v)
            lines.append(f"{key:<20} {shown:<8} ({self.sources[key]})")
        return "\n".join(lines)


def _read(path: Path, shared: bool = False) -> Dict[str, Any]:
    """A limits file's object, {} when it is not there. shared: a
    .proofs-local.json, which also holds the run's settings
    (workspace/settings.py) — only its code.* keys are limits."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LimitsError(f"{path} is not a readable limits file: {e}") from e
    if not isinstance(data, dict):
        raise LimitsError(f"{path} must hold a JSON object")
    if shared:
        data = {k: v for k, v in data.items() if k.startswith("code.")}
    unknown = sorted(set(data) - set(KEYS))
    if unknown:
        raise LimitsError(
            f"{path}: unknown key(s) {', '.join(unknown)}; the keys are "
            f"{' '.join(KEYS)}"
        )
    return data


def resolve(
    workspace_root: Optional[Path],
    conjecture_dir: Optional[Path],
    flags: Optional[Mapping[str, Any]] = None,
) -> Limits:
    """The limits in effect, key by key (see the module docstring). flags
    maps a key to the value a --code-* flag gave, None for a flag not
    passed."""
    layers: List[Tuple[str, Mapping[str, Any]]] = [("default", DEFAULTS)]
    def label(p: Path) -> str:
        if workspace_root is not None:
            try:
                return str(p.relative_to(workspace_root))
            except ValueError:
                pass
        return str(p)

    if workspace_root is not None:
        p = workspace_root / LOCAL_FILENAME
        layers.append((label(p), _read(p, shared=True)))
    if conjecture_dir is not None:
        p = conjecture_dir / CONJECTURE_FILENAME
        layers.append((label(p), _read(p)))
        p = conjecture_dir / LOCAL_FILENAME
        layers.append((label(p), _read(p, shared=True)))
    if flags:
        layers.append(("flag", {k: v for k, v in flags.items() if v is not None}))
    values: Dict[str, int] = {}
    sources: Dict[str, str] = {}
    for source, layer in layers:
        for key, raw in layer.items():
            try:
                values[key] = _parse(key, raw)
            except ValueError as e:
                raise LimitsError(f"{source}: {e}") from None
            sources[key] = source
    return Limits(
        **{key.split(".", 1)[1]: values[key] for key in KEYS},
        sources=sources,
    )


def total_memory(limits: Limits, loops: int) -> int:
    """What a command running loops scripts at once may hold at most: every
    script at its cap, plus the reserve for proofs itself."""
    return max(1, loops) * limits.memory + limits.reserve_memory


def total_tasks(limits: Limits, loops: int) -> int:
    """The tasks such a command may have at most: every script at its cap,
    plus room for proofs' own threads."""
    return max(1, loops) * limits.max_tasks + 256


def check(limits: Limits) -> List[str]:
    """Warnings about limits that work against each other on this machine.
    None of them stops a run."""
    warnings: List[str] = []
    cpus = os.cpu_count()
    if cpus is not None and limits.loops * limits.threads > cpus:
        warnings.append(
            f"code.loops x code.threads = {limits.loops * limits.threads} is "
            f"more than this machine's {cpus} hardware threads: executions "
            f"running together will slow each other down"
        )
    if limits.max_tasks < limits.threads + 8:
        warnings.append(
            f"code.max_tasks ({limits.max_tasks}) leaves little room above "
            f"code.threads ({limits.threads}): Sage's helper processes count "
            f"against it too"
        )
    return warnings
