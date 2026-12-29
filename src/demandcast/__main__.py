"""Allow ``python -m demandcast`` as well as the ``demandcast`` script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
