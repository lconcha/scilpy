#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

from scilpy.io.fetcher import get_testing_files_dict, fetch_data


# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['others.zip'])
tmp_dir = tempfile.TemporaryDirectory()


def test_help_option(script_runner):
    ret = script_runner.run(['scil_gradients_generate_sampling', '--help'])
    assert ret.success


def test_execution_others(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    ret = script_runner.run(['scil_gradients_generate_sampling',
                             '6', '6', 'encoding.b', '--mrtrix', '--eddy',
                             '--duty', '--b0_every', '25', '--b0_end',
                             '--bvals', '800', '1200'])
    assert ret.success


def test_execution_incremental(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    ret = script_runner.run(['scil_gradients_generate_sampling',
                             '6', '12', 'encoding_incr', '--fsl', '--eddy',
                             '--incremental', '--b0_every', '6',
                             '--print_gaps', '--save_png', '--save_html',
                             '--bvals', '1000', '2000'])
    assert ret.success


def test_incremental_and_duty_exclusive(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    ret = script_runner.run(['scil_gradients_generate_sampling',
                             '6', 'encoding_bad', '--fsl', '--duty',
                             '--incremental', '--bvals', '1000'])
    assert not ret.success
