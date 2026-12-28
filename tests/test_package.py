"""Smoke test ensuring the egovio package imports cleanly."""

import egovio


def test_package_version() -> None:
    assert isinstance(egovio.__version__, str)
    assert len(egovio.__version__) > 0
