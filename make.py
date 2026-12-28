"""Convenience entry point: `python make.py <video>` == `python -m studio run <video>`."""
import sys

from studio.cli import main

if __name__ == "__main__":
    sys.exit(main())
