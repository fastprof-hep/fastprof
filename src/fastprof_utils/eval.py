#! /usr/bin/env python

__doc__ = """
*Evaluate the likelihood at given parameter values*

"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import matplotlib.pyplot as plt
import numpy as np
import json
import time

from fastprof import OptiMinimizer, Raster, TMuCalculator, PLRScan1D, PLRScan2D, NPScan, pretty_dict
from fastprof_utils import make_llh, make_hypos, init_calc, try_loading_results, set_pois


####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("eval.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"    , type=str  , required=True    , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"     , type=str  , default=None     , help="Use the dataset stored in the specified markup file")
  parser.add_argument("-r", "--reparam"       , type=str  , default=None     , help="Specify a reparameterization applied to the model")
  parser.add_argument("-y", "--hypos"         , type=str  , required=True    , help="List of POI values (poi1=val1,poi2=val2|..., val1X a number or min:max:nvals[+])")
  parser.add_argument("-g", "--gradients"     , action='store_true'          , help="If true, also output the local gradients.")
  parser.add_argument("-p", "--nps"           , type=str  , default=None     , help="List of NPs to output")
  parser.add_argument("-o", "--output-file"   , type=str  , default=None     , help="Name of output file")
  parser.add_argument("-x", "--overwrite"     , action='store_true'          , help="Force a repeat of the computation, ignoring data in output file if it already exists.")
  parser.add_argument(      "--exp-impacts"   , action='store_true'          , help="Use exponential NP impact")
  parser.add_argument("-i", "--iterations"    , type=int  , default=1        , help="Number of iterations to perform for NP computation")
  parser.add_argument(      "--regularize"    , type=float, default=None     , help="Set loose constraints at specified N_sigmas on free NPs to avoid flat directions")
  parser.add_argument(      "--cutoff"        , type=float, default=None     , help="Cutoff to regularize the impact of NPs")
  parser.add_argument("-v", "--verbosity"     , type=int  , default=0        , help="Verbosity level")
  parser.add_argument("-t", "--show-timing"   , action='store_true'          , help="Enables printout of timing information")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if options is None :
    parser.print_help()
    sys.exit(0)

  if options.show_timing : start_time = time.time()

  results_file = None if options.output_file is None else options.output_file if options.output_file[-5:] == '.json' else options.output_file + '.json'

  llh = make_llh(options)
  hypos = make_hypos(llh, options)
  # Will raise an exception if one of the hypos is invalid
  for hypo in hypos : llh.check_pois(hypo)

  results = []
  nps = []
  if options.show_timing : comp_start_time = time.time()
  for hypo in hypos :
    result = {}
    for par in llh.pois : result[par] = hypo[par]
    if options.verbosity > 1 : print(f"Evaluating likelihood {llh.name} at POI values {hypo}")
    result['nll'] = llh.nll(hypo)
    if options.gradients : result['gradients'] = llh.gradient(hypo)
    if options.nps is not None :
      np_values = llh.nps(hypo, with_errors=True)
      # First run: check that the specified NPs are valid
      if len(results) == 0 :
        pars = options.nps.replace(' ', '').split(',')
        for par in pars :
          if par in np_values :
            nps.append(par)
          else :
            print(f"Warning: no parameter '{par}' found in likelihood, ignoring. Known parameters are {str(np_values.keys())}.")
      for par in nps : result[par] = np_values[par]
    results.append(result)
  if options.show_timing : comp_stop_time = time.time()

  if options.verbosity >= 0 :
    output = ''
    for par in llh.pois : output += f'| {par:10s}'
    for par in nps      : output += f'| {par:10s}'
    output += f'| {'nll':15s}'
    if options.gradients : output += f' | {'gradients'}'
    output += '\n'
    for result in results :
      for par in llh.pois : output += f'| {result[par]:<10g}'
      for par in nps      : output += f'| {result[par]:<10g}'
      output   += f'| {result['nll']:<15g}'
      if options.gradients : output += f' | {result['gradients']}'
      output += '\n'
    print(output, end='') # to avoid printing an extra endline

  if options.show_timing :
    stop_time = time.time()
    print("##           Setup time : %g s" % (comp_start_time - start_time))
    print("##     Computation time : %g s" % (comp_stop_time - comp_start_time))
    print("## Post-processing time : %g s" % (stop_time - comp_stop_time))

  if results_file is not None :
    with open(results_file, 'w') as fd:
      json.dump(results, fd, ensure_ascii=True, indent=3)

if __name__ == '__main__' : run()
