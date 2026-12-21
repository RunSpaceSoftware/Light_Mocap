"""Optional tracking add-ons: hands/fingers and head/face (off by default).

Crops are cut from the FULL-resolution source frame (the 960 px pose frame is
too coarse for fingers) and placed from the body pose joints (see crops.py).
"""
from __future__ import annotations
