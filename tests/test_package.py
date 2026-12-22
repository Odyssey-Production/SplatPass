from importlib.metadata import version

import splatpass


def test_version_matches_the_package() -> None:
    assert splatpass.__version__ == version("splatpass")
