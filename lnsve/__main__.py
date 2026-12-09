"""python -m lnsve rough_heston_capacity --workers 8: the same as python -m lnsve.experiments."""

from .experiments import main

# Needed: the worker processes import the main module again (spawn on macOS) and
# must not start the experiments themselves.
if __name__ == "__main__":
    main()
