"""Pure parser for PBS Pro's ``qstat -u <user> [-x]`` tabular output.

Parsing only, as :mod:`chemistry_helpers.slurm`: nothing here runs ``qstat`` or knows a
cluster; the ssh call stays with each consumer. Two consumers had the same line rules
(``protein_validation_pipeline.queues`` and ``dihedral_scan_service.remote.gadi``, which
``rotamer_ladder`` uses); review 2026-12, duplication A6.

Line rules: blank lines, ``-`` rule lines and the ``Job id`` header are skipped; a job
line has at least four fields and a ``.`` in its first (the full id,
``177511843.gadi-pbs``); its state is the **second-to-last** field, the one piece of the
layout every PBS Pro qstat variant here agrees on, and must be one character; its name is
the second field (``Job id  Name  User  Time Use  S  Queue``). Pure stdlib.
"""
from typing import Dict, List, Tuple


def qstat_rows(text: str) -> List[Tuple[str, str, str]]:
    """``[(full job id, state, name)]`` for every job line of ``text``, in file order."""
    rows: List[Tuple[str, str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("Job id"):
            continue
        parts = stripped.split()
        if len(parts) < 4 or "." not in parts[0]:
            continue
        state = parts[-2]
        if len(state) != 1:
            continue
        rows.append((parts[0], state, parts[1]))
    return rows


def parse_qstat(text: str) -> Dict[str, Tuple[str, str]]:
    """``{job id: (state, name)}``, indexed by the full id and by its numeric part.

    qstat prints the full id or only the numeric part depending on the terminal width,
    and a caller holds whichever ``qsub`` printed, so both are keys. A full id seen twice
    keeps its last line; a numeric part keeps the first job that had it."""
    out: Dict[str, Tuple[str, str]] = {}
    for job_id, state, name in qstat_rows(text):
        out[job_id] = (state, name)
        out.setdefault(job_id.split(".")[0], (state, name))
    return out
