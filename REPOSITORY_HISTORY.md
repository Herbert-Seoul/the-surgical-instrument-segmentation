# Repository History

This repository is a public release snapshot.

Before publication, the project files were moved from a private working
directory into a clean repository so that readers can clone, inspect, and
reproduce the analysis from a stable starting point. Local environment files,
caches, temporary outputs, ad hoc console logs, and earlier setup iterations
were not included.

The source code, tests, configuration files, data provenance notes, reference
figures, committed metric artifacts, and Git LFS pointer files are intended to
be reviewed from this release state.

To verify the project from a fresh clone, run:

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
```
