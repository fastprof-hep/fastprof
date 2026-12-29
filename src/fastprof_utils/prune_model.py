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
import re

from fastprof import Model, Data, NPPruner, SamplePruner
from fastprof_utils import make_llh, process_setvals, process_nps


####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("prune_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"        , type=str  , required=True    , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"         , type=str  , default=None     , help="Use the dataset stored in the specified markup file")
  parser.add_argument("-o", "--output-file"       , type=str  , required=True    , help="Name of output file")
  parser.add_argument("-p", "--nps"               , type=str  , default=None     , help="NPs to prune (see below).")
  parser.add_argument("-f", "--par-file"          , type=str  , default=None     , help="Name of file containing NP values")
  parser.add_argument("-s", "--scaled-values"     , action='store_true'          , help="Indicates that the values provided with --nps are scaled (i.e. as pulls)")
  parser.add_argument("-i", "--min-np-impact"     , type=float, default=None     , help="Prune away NPs with an impact below the specified threshold")
  parser.add_argument("-z", "--min-sample-signif" , type=float, default=None     , help="Prune away samples with significance below the specified threshold")  
  parser.add_argument(      "--method"       , type=str, default='merge_existing', help="Method for sample pruning (merge_together, merge_existing or just prune)")
  parser.add_argument("-c", "--channels"          , type=str  , default=None     , help="Channels to prune [chan1,chan2...]")
  parser.add_argument("-v", "--verbosity"         , type=int  , default=0        , help="Verbosity level")
  parser.epilog = "NP values can be specified directly in the -p/--nps argument as par1=val1,par2=val2..., or a file containing the values can be specified using the -f/--par-file option. In the latter case, -p/--nps should only provide a comma-separated list of NPs, par1,par2,... By default NP values are unscaled (i.e. in their original form), but scaled values (i.e. pulls) can be used by activating the --scaled-values flag"
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  llh = make_llh(options)
  if options.output_file.endswith('.json') : options.output_file = options.output_file[:-5]

  if options.channels is not None :
    channel_specs = options.channels.replace(' ', '').replace('\n', '').split(',')
    to_remove = {}
    for channel_spec in channel_specs :
      matching = [ channel for channel in llh.model.channels if re.fullmatch(channel_spec, channel) ]
      if len(matching) == 0 :
        raise KeyError(f"No channels matching pattern '{channel_spec}'.")
      if options.verbosity > 0 :
        print(f"Removing channel '{match}'.")
      for match in matching : del llh.model.channels[match]


  if options.min_sample_signif is not None :
    llh.model = SamplePruner(llh.model, options.verbosity).prune(options.min_sample_signif, options.method)
    llh.data.model = llh.model

  if options.nps is not None :
    if options.par_file is not None :
      pars = process_nps(options.nps, llh, check_nps=True)
      if options.par_file.endswith('.json') : options.par_file = options.par_file[:-5]
      with open(options.par_file + '.json') as fd :
        sdict = json.load(fd) # support YAML eventually ?
        if 'NPs' not in sdict :
          print(f"ERROR : file '{options.par_file + '.json'}' does not contain nuisance parameter values")
        par_dict = {}
        for par in pars :
          try :
            par_dict[par] = llh.model.nps[par].scaled_value(sdict['NPs'][par]['value'])
          except Exception as inst :
            print(inst)
            raise KeyError(f"ERROR : file '{options.par_file + '.json'}' does not contain a value for nuisance parameter '{par}'")
    else :
      par_dict = process_setvals(options.nps, llh.model, match_pois=False, match_nps=True, scale_np_values=not options.scaled_values)
    # Note that the NP values in par_dict are *scaled* (either provided that way by the user, or scaled by the parser)
    NPPruner(llh.model, options.verbosity).remove_nps(par_dict)
  
  if options.min_np_impact is not None :
    NPPruner(llh.model, options.verbosity).prune(options.min_np_impact)

  llh.save('%s.json' % options.output_file)

if __name__ == '__main__' : run()
