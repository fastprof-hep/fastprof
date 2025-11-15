#! /usr/bin/env python

__doc__ = """
*Prune model NPs*

"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import matplotlib.pyplot as plt
import numpy as np
import json

from fastprof import Model, Data, NPPruner, SamplePruner
from fastprof_utils import make_llh, process_setvals


####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("prune_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"        , type=str  , required=True    , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"         , type=str  , default=None     , help="Use the dataset stored in the specified markup file")
  parser.add_argument("-o", "--output-file"       , type=str  , required=True    , help="Name of output file")
  parser.add_argument("-p", "--nps"               , type=str  , default=None     , help="NPs to prune and value to assign (par1=val1,par2=val2...). By default values are unscaled (i.e. in original form), but this can be changed to scaled (i.e. pulls) using the --scaled-values flag")
  parser.add_argument("-s", "--scaled-values"     , action='store_true'          , help="Indicates that the values provided with --nps are scaled (i.e. as pulls)")
  parser.add_argument("-i", "--min-np-impact"     , type=float, default=None     , help="Prune away NPs with an impact below the specified threshold")
  parser.add_argument("-z", "--min-sample-signif" , type=float, default=None     , help="Prune away samples with significance below the specified threshold")  
  parser.add_argument("-v", "--verbosity"         , type=int  , default=0        , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  llh = make_llh(options)
  if options.output_file.endswith('.json') : options.output_file = options.output_file[:-5]

  if options.min_sample_signif is not None :
    SamplePruner(llh.model, options.verbosity).prune(options.min_sample_signif)

  if options.nps is not None :
    par_dict = process_setvals(options.nps, llh.model, match_pois=False, match_nps=True, scale_np_values=not options.scaled_values)
    # Note that the NP values in par_dict are *scaled* (either provided that way by the user, or scaled by the parser)
    NPPruner(llh.model, options.verbosity).remove_nps(par_dict)
  
  if options.min_np_impact is not None :
    NPPruner(llh.model, options.verbosity).prune(options.min_np_impact)

  llh.save('%s.json' % options.output_file)

if __name__ == '__main__' : run()
