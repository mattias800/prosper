"""Dependency names that compiler_dependencies.py reads out of a compiler's `-M` output."""

import pytest
from compiler_dependencies import make_tokens


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("a.cpp b.hpp", ["a.cpp", "b.hpp"]),
        ("  a.cpp \t\n b.hpp  ", ["a.cpp", "b.hpp"]),
        (r"C:\repo\src\a.cpp C:\repo\b.hpp", [r"C:\repo\src\a.cpp", r"C:\repo\b.hpp"]),
        (r"C:/Program\ Files/x.h y.h", ["C:/Program Files/x.h", "y.h"]),
        (r"with\#hash.h back\\slash.h", ["with#hash.h", r"back\slash.h"]),
        (r"two\\ names", ["two\\", "names"]),
        (r"\ leading.h", [" leading.h"]),
        ("", []),
    ],
)
def test_make_tokens_decodes_only_make_escapes(text, names):
    assert make_tokens(text) == names


@pytest.mark.parametrize("text", ["$(HOME)/a.h", "a.h b$$.h", r"a\$.h"])
def test_make_expansion_is_refused(text):
    with pytest.raises(ValueError, match="Make expansion"):
        make_tokens(text)
