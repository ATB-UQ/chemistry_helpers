"""chemistry_helpers.pbs against the two copies it replaces (review 2026-12, duplication A6).

One difference, on purpose: the protein_validation_pipeline copy took the job name from the
fourth field, which is the ``Time Use`` column; the name is the second. Nothing read that
field (``QueueEntry.name`` is set for PBS and never used), so states and keys are compared.

``copy_pvp`` and ``copy_scan`` are the bodies of ``protein_validation_pipeline.queues.parse_qstat``
and ``dihedral_scan_service.remote.gadi.parse_qstat`` as of 2026-12-25, reduced to plain
tuples; both consumers now wrap ``chemistry_helpers.pbs``.
"""
import pytest

from chemistry_helpers.pbs import parse_qstat, qstat_rows

QSTAT = """Job id               Name             User             Time Use S Queue
-------------------- ---------------- ---------------- -------- - -----
177511843.gadi-pbs   ap_gr1s2         mzs564           04:12:33 R normal
177511844.gadi-pbs   gb1_gr1s1        mzs564           00:00:00 Q normal
177511845.gadi-pbs   ses_gr1s1        mzs564           10:00:01 F normal
177511846            numeric_only     mzs564           00:00:00 Q normal
177511847.gadi-pbs   x                mzs564           --       EE normal
177511848.gadi-pbs   short
177511849.gadi-pbs   dup              mzs564           00:00:01 R normal
177511849.gadi-pbs   dup              mzs564           00:00:02 E normal
177511849.other      clash            mzs564           00:00:02 H normal

  \t
"""


def copy_pvp(text):        # protein_validation_pipeline.queues.parse_qstat, entry -> (id, state, name)
    entries = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('-') or stripped.startswith('Job id'):
            continue
        parts = stripped.split()
        if len(parts) < 4 or '.' not in parts[0]:
            continue
        job_id = parts[0]
        state = parts[-2] if len(parts) >= 2 else ''
        if len(state) != 1:
            continue
        entry = (job_id, state, parts[3] if len(parts) > 3 else '')
        entries[job_id] = entry
        entries.setdefault(job_id.split('.')[0], entry)
    return entries


def copy_scan(text):       # dihedral_scan_service.remote.gadi.parse_qstat
    states = {}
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
        states[parts[0]] = state
        states.setdefault(parts[0].split(".")[0], state)
    return states


@pytest.mark.parametrize("text", [QSTAT, "", "Job id  Name\n------- ----\n", QSTAT.replace("\n", "\r\n")])
def test_same_answer_as_both_copies(text):
    parsed = parse_qstat(text)
    assert {k: s for k, (s, _) in parsed.items()} == copy_scan(text)
    assert list(parsed) == list(copy_scan(text))
    assert {k: s for k, (_, s, _) in copy_pvp(text).items()} == {k: s for k, (s, _) in parsed.items()}
    assert list(copy_pvp(text)) == list(parsed)


def test_rows_and_both_keys():
    rows = qstat_rows(QSTAT)
    assert rows[0] == ("177511843.gadi-pbs", "R", "ap_gr1s2")
    assert [r[0] for r in rows].count("177511849.gadi-pbs") == 2
    parsed = parse_qstat(QSTAT)
    assert parsed["177511843"] == parsed["177511843.gadi-pbs"] == ("R", "ap_gr1s2")
    assert "177511846" not in parsed and "177511847.gadi-pbs" not in parsed
    assert parsed["177511849.gadi-pbs"] == ("E", "dup")     # last line of a repeated id
    assert parsed["177511849"] == ("R", "dup")              # first job with that number
