# chemistry_helpers

Small chemistry and process primitives with no configuration or database (numpy is the one
dependency): PDB parsing/formatting, a hardened OpenBabel wrapper and the shared implementations
listed below. Author: Bertrand Caron. Library, **live-support**, imported
by some twenty siblings (`atb_helpers` wraps it with platform config).

## Modules (`src/chemistry_helpers/`)
* `pdb.py`: PDB format v3.3 handling. `PDB_Atom`, `pdb_atoms_in`, `str_for_pdb_atom`,
  `pdb_str_from`, `get_coords_from_pdbstr`, `pdb_formula(_string)`, `pdb_total_charge`,
  `remove_pdb_charges`, `substitute_coordinates_in`.
* `babel.py`: `babel_output(data, in_format=..., out_format=..., timeout=...)` runs `babel` in a
  killable child (communicate timeout; orphaned children killed with `PR_SET_PDEATHSIG`); raises
  `BabelTimeoutError` / `BabelFailure` / `Babel_Screw_Up`; `dump_babel_failure` writes failing
  inputs under `$WORKDIR/chemistry_helpers/babel_failures` (override `ATB_CHEMISTRY_HELPERS_BABEL_FAILURE_DIR`; capped at 400 files / 50 MB, oldest deleted; full md5 names). Any exception (incl. BaseException) kills the babel process group. Defaults to `/usr/local/bin/babel`; `atb_helpers.babel` passes the
  configured path and timeout instead.
* `io.py`: `decode_if_necessary`, `encode_if_necessary`, `can_encode_and_decode`.
* `pdb.py` also has `read_pdb_arrays` (names, elements, coordinates).
* `geometry.py`: Kabsch superposition; `dihedral` (degrees, IUPAC sign, the reference every copy is tested against). `gromos_blocks.py`: GROMOS block-text splitter.
  `process.py`: run a child with a timeout, killing its process group. `slurm.py`: `squeue`/`sbatch`
  output parsers; `pbs.py`: the PBS `qstat` parser. `bond_order_model.py`: the Lewis-structure constraint model shared by
  `atb_helpers.bond_orders` and `fragment_capping`. Each module's docstring states its contract.

```python
from chemistry_helpers.babel import babel_output
inchi = babel_output('CCC', in_format='smiles', out_format='inchi')
```

## Configuration
None of its own: `babel_executable`, `babel_libdir` and `timeout` are arguments. Needs an
OpenBabel `babel` executable (platform: `/usr/local/bin/babel`).

## Packaging and tests
setuptools `pyproject.toml` + `setup.cfg` (`src` layout); depends on `numpy` only. Tests: `pytest` from the repo root (fake babel scripts; failure dumps go to a
temp dir, never `logs/`). The
`Makefile` is a py3.5-era pylint/mypy relic.

## Duplication
`pdb.py` helpers are copied (same names, same code) in `NXMol`'s
`chemistry_data_structure/parsing/pdb.py`; `atb_helpers` has its own `pdb.py`, `babel.py`, `io.py`
that layer on this package. See `atb_helpers/README.md`.
