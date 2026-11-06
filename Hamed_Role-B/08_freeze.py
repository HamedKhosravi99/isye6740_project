"""Stage 6, first job: freeze every selected setting and hash the prediction code.

    python Hamed_Role-B/08_freeze.py

Every later test job checks against this record and refuses to run if anything changed.
"""
from common import freeze

if __name__ == "__main__":
    freeze()
