.PHONY: check

check:
	PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m compileall -q .
	PYTHONPYCACHEPREFIX=/tmp/magnet-pycache python -m unittest discover -s tests -v
	python scripts/validate_release.py
