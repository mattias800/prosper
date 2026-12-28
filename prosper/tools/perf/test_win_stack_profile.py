"""Tests for win_stack_profile's symbol lookup, naming and classification.

They use recorded frames and `nm` text, so they run on every system. The last one walks a real
stack and needs Windows.
"""

import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import win_stack_profile as wsp  # noqa: E402

NM = """\
0000000140001000 T first
0000000140001000 r .rdata
0000000140001100 t prosper::(anonymous namespace)::copy(void*, std::span<int, 4ull>)
0000000140001200 D data_is_not_code
0000000140001300 T prosper::Cache<int, std::less<int> >::find(int) const
""".splitlines()


def symbols():
    return wsp.Symbols(NM, 0x140000000, 0x2000)


def test_an_address_belongs_to_the_function_that_starts_before_it():
    assert symbols().name(0x10FF) == "first"
    assert symbols().name(0x1100) == "prosper::{anon}::copy"
    assert symbols().name(0x1250) == "prosper::{anon}::copy"  # data is no function
    assert symbols().name(0x1300) == "prosper::Cache::find"


def test_an_address_before_the_first_function_has_no_name():
    assert symbols().name(0x10) is None


@pytest.mark.parametrize(
    "name, short",
    [
        ("operator<(int, int)", "operator<"),
        ("a::operator()(int) const", "a::operator()"),
        ("f(int) [clone .isra.0]", "f"),
        ("void std::sort<int*>(int*, int*)", "void std::sort"),
    ],
)
def test_names_lose_only_parameters_and_template_arguments(name, short):
    assert wsp.shorten(name) == short


def test_a_wait_is_charged_to_the_program_function_that_waits():
    stack = [
        ("ntdll.dll", "NtWaitForSingleObject"),
        ("kernelbase.dll", "WaitForSingleObjectEx"),
        ("", "wait_for_dispatch"),
        ("", "main"),
    ]
    assert wsp.classify(stack) == (
        "waiting",
        "wait_for_dispatch (in ntdll.dll!NtWaitForSingleObject)",
        ["main"],
    )


def test_program_and_driver_frames_are_not_taken_for_system_ones():
    assert wsp.classify([("", "NtWaitForNothing_mine")])[1] == "NtWaitForNothing_mine"
    assert wsp.classify([("nvoglv64.dll", "+0x10"), ("", "submit")]) == (
        "running",
        "nvoglv64.dll!+0x10",
        ["submit"],
    )


def test_an_unnamed_system_function_is_not_called_a_wait():
    assert wsp.classify([("ntdll.dll", "+0x10"), ("", "f")])[0] == "running"


def test_guest_code_is_reported_as_such():
    assert wsp.classify([("", "hle_memcpy"), ("guest", "guest code")])[2] == ["guest code"]


def test_the_filter_says_how_many_samples_it_left():
    text = wsp.report([[("", "a")], [("", "b")], [("", "b")]], under="b")
    assert "samples 2 of 3 under 'b'" in text and "a\n" not in text


def test_no_matching_sample_gives_no_shares():
    text = wsp.report([[("", "a")]], under="missing")
    assert "samples 0 of 1" in text and "%" not in text


@pytest.mark.skipif(sys.platform != "win32", reason="reads the stack of a Windows process")
def test_a_sleeping_process_is_seen_waiting_and_goes_on():
    if not wsp.shutil.which("nm"):
        pytest.skip("nm is not on PATH")
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3); print('done')"],
        stdout=subprocess.PIPE,
        text=True,
    )
    time.sleep(1)
    process = wsp.Process(child.pid)
    threads = [wsp.Thread(tid) for tid in process.threads()]
    for thread in threads:
        thread.sample(process)
    states = {wsp.classify(stack)[0] for thread in threads for stack in thread.samples}
    assert "waiting" in states
    assert child.communicate(timeout=20)[0].strip() == "done"
