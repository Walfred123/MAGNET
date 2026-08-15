# Contributing

Contributions should preserve the distinction between implemented, observed, and paper-facing
claims.

Before submitting a change:

1. run `PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m compileall -q .`;
2. run `python -m unittest discover -s tests -v`;
3. run `python scripts/validate_release.py`;
4. add or update a focused configuration/test for behavior changes;
5. avoid committing data, checkpoints, logs, absolute paths, or credentials;
6. document any numerical result with its resolved configuration and raw metric artifact.
