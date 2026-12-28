#! /usr/bin/env python

__doc__ = """
*Plot nuisance parameter impacts*

"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import matplotlib.pyplot as plt
import numpy as np
import json

from fastprof import PlotImpacts
from fastprof_utils import make_llh, make_minimizer, set_pois



####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("prune_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"    , type=str  , required=True     , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"     , type=str  , default=''        , help="Name of markup file defining the dataset (optional, otherwise taken from model file)")
  parser.add_argument("-r", "--reparam"       , type=str  , default=None      , help="Specify a reparameterization applied to the model")
  parser.add_argument("-a", "--asimov"        , type=str  , default=None      , help="Use an Asimov dataset for the specified POI values (format: 'poi1=xx,poi2=yy'")
  parser.add_argument(      "--method"        , type=str  , default=None      , help="Method to use for minimization (default: 'scalar' for 1D, 'L-BFGS-B' for >1D")
  parser.add_argument(      "--ftol"          , type=float, default=1E-5      , help="Minimization tolerance on the function value")
  parser.add_argument(      "--gtol"          , type=float, default=1E-5      , help="Minimization tolerance on the gradient value")
  parser.add_argument(      "--num-grad"      , action='store_true'           , help="Force the use of a numerical gradient computation")
  parser.add_argument(      "--exp-impacts"   , action='store_true'           , help="Use exponential NP impact")
  parser.add_argument("-o", "--output-file"   , type=str  , required=True     , help="Name of output file")
  parser.add_argument(      "--par"           , type=str  , required=True     , help="Parameter of interest on which to compute impacts")
  parser.add_argument("-n", "--max_npar"      , type=int  , default=20        , help="Maximum number of NPs to plot")
  parser.add_argument("-v", "--verbosity"     , type=int  , default=0         , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  llh = make_llh(options)
  opti = make_minimizer(llh, options)

  if options.output_file.endswith('.json') : options.output_file = options.output_file[:-5]
  impacts = PlotImpacts(options.par, llh, opti)
  try :
    with open(options.output_file + '_impacts.json') as fd :
      impact_data = json.load(fd)
      print(f"INFO: Using NP impact data loaded from file {options.output_file + '_impacts.json'} .")
  except FileNotFoundError :
    impact_data = impacts.impacts()
    with open(options.output_file + '_impacts.json', 'w') as fd :
      json.dump(impact_data, fd, ensure_ascii=True, indent=3)

  impacts.plot(options.max_npar, output=options.output_file, impact_data=impact_data)

if __name__ == '__main__' : run()
