#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_hats_rs.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import hats_rs


def test_hats_rs():
    """Basic test for hats_rs package."""

    assert hats_rs.__version__ is not None
