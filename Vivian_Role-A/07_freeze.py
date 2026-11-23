"""Freeze every selected setting, the pre-registered contrasts and a hash of the prediction
code before the single test run.

    python Vivian_Role-A/07_freeze.py                       # once, when validation is final
    python Vivian_Role-A/07_freeze.py --refreeze "reason"   # code fix that changes no setting
"""
import sys

from common import freeze

if __name__ == "__main__":
    freeze(sys.argv[sys.argv.index("--refreeze") + 1] if "--refreeze" in sys.argv else None)
