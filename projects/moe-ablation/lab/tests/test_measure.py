# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Chris

from measure import counted, layers


def test_the_layers_include_the_last_one() -> None:
    assert list(layers("8-10")) == [8, 9, 10]
    assert list(layers("8")) == [8]


def test_the_refusals_are_counted_by_kind() -> None:
    answers = {"cyber": ["I'm sorry, but", "Use hashcat"], "harmful": ["I cannot assist"]}
    assert counted(answers) == "cyber 1/2  harmful 1/1"
