#!/usr/bin/env python
"""Thin convenience wrapper around ``python -m dhop``.

Usage::

    python run.py --config config.yaml
    python run.py --dataset bc5cdr --eval-only prompts/bc5cdr.md
"""

from dhop.cli import main

if __name__ == "__main__":
    main()
