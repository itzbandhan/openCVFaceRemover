#!/usr/bin/env python3
"""Entry point: python face_quarantine.py --help"""
import sys

from facequarantine.cli import main

if __name__ == "__main__":
    sys.exit(main())
