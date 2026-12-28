#! /usr/bin/env python

__doc__ = """
*Print out model [and dataset] information*

Prints out information on a model (defined using the `--model-file` argument)
and optionally  a dataset (`--data-file` argument).
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import numpy as np
from fastprof_utils import make_llh
from fastprof import counting_significance

####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("fit_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"       , type=str  , required=True   , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"        , type=str  , default=''      , help="Name of markup file defining the dataset (optional, otherwise taken from model file)")
  parser.add_argument("-v", "--verbosity"        , type=int  , default=1       , help="Verbosity level")
  parser.add_argument("-p", "--no-pois"          , action='store_true'         , help="Do not show POI information.")
  parser.add_argument("-n", "--no-nps"           , action='store_true'         , help="Do not show NP information.")
  parser.add_argument("-a", "--no-aux"           , action='store_true'         , help="Do not show Aux obs information.")
  parser.add_argument("-c", "--no-channels"      , action='store_true'         , help="Do not show channel information.")
  parser.add_argument("-s", "--no-samples"       , action='store_true'         , help="Do not show sample information.")
  parser.add_argument("-t", "--no-data"          , action='store_true'         , help="Do not show data information.")
  parser.add_argument("-i", "--large-impacts"    , type=float, default=None    , help="Print impacts larger than the provided value")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args()
  if not options :
    parser.print_help()
    return

  llh = make_llh(options)

  if not (options.no_pois and options.no_nps and options.no_aux and options.no_channels) :
    print('')
    print('Model')
    print('=====')
    print(llh.model.string_repr(verbosity=options.verbosity, show_pois=not options.no_pois, show_nps=not options.no_nps,
                                show_aux=not options.no_aux, show_channels=not options.no_channels, show_samples=not options.no_samples))
  if options.large_impacts :
    print('Large impacts')
    current_channel = None
    current_sample = None
    for channel in llh.model.channels.values() :
      offset = llh.model.channel_offsets[channel.name]
      total_yields = np.sum(llh.model.ref_yields[:,offset:offset + channel.nbins()], axis=0)
      for sample in channel.samples.values() :
        for par in llh.model.nps :
          impacts = sample.impact(par)
          yields = sample.nominal_yields
          if all(abs(impacts) < options.large_impacts) : continue
          if current_channel is None :
            current_channel = channel.name
            print('-', current_channel)
          if current_sample is None :
            current_sample = sample.name
            print('  o', current_sample, f'(z = {counting_significance(yields, total_yields):.3f}, max fraction = {np.max(yields/total_yields):.4f})')
          print('    -', par, impacts)
        current_sample = None
      current_channel = None

  if not options.no_data and llh.data is not None :
    print('\n##########################################\n')
    print('')
    print('Data')
    print('====')
    print(llh.data.string_repr(verbosity=options.verbosity, show_aux=not options.no_aux))


if __name__ == '__main__' : run()
