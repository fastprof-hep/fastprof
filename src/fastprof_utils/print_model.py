#! /usr/bin/env python

__doc__ = """
*Print out model [and dataset] information*

Prints out information on a model (defined using the `--model-file` argument)
and optionally  a dataset (`--data-file` argument).
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from fastprof_utils import make_llh

####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("fit_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"       , type=str  , required=True   , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"        , type=str  , default=''      , help="Name of markup file defining the dataset (optional, otherwise taken from model file)")
  parser.add_argument("-v", "--verbosity"        , type = int, default=1       , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args()
  if not options :
    parser.print_help()
    return

  llh = make_llh(options)

  print('')
  print('Model')
  print('=====')
  print(llh.model.string_repr(verbosity=options.verbosity))
  if llh.data is not None :
    print('\n##########################################\n')
    print('')
    print('Data')
    print('====')
    print(llh.data.string_repr(verbosity=options.verbosity))


if __name__ == '__main__' : run()
