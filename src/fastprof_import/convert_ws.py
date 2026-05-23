#! /usr/bin/env python

__doc__ = """
*Convert a ROOT workspace into fastprof markup format*

The script takes as input a ROOT workspace, and converts the contents
into the definition file of a linear model, as follows:

The model POIs and NPs are taken from the `ModelConfig` object. The model PDF is also 
taken from the `ModelConfig`, and the following cases are currently supported:

* The model is *unbinned*: The channel observable is taken from the PDF,
  and the binning from the `-b` option.

  * If the PDF is a `RooAddPdf`, the components of the sum are 
    used to define the samples of a single channel. 

  * If the PDF is a `RooSimultaneous`, the states of the PDF are taken
    to correspond each to a separate channel. Each channel must have a 
    PDF of *RooAddPdf* type, which is then treated as above.

* The model is *binned* : the channel PDF must then be a RooPoisson, 
  with an expected yield given by a RooAddition. The samples are given
  from the terms in the RooAddition.

Nominal yields in each bin are computed either from integrating the PDF of each
sample in each channel, for the unbinned case, or taking the Poisson yield
for the binned case.

Linear impacts are computed by changing the values of the NPs as 
specified by the `--variations` option. By default :math:`\\pm 1 \\sigma`
variations are used. The impact on each sample are separated by setting
the normalizations of all but one to zero for each in turn. Variations
which are present when all normalizations are set to 0 are assigned to
the default sample, specified by the `--default-sample` option.

NP central values and uncertainties taken from directly from the workspace,
or from a fit to data (`--data-file` option) or to an Asimov dataset
(`--asimov` option). The same applied to the POI value used to define
the nominal yields. If the POI value leads to a normalization of 0, the POI
is instead set to twice its uncertainty. Prior to computations,
the model can be adjusted using the `--setval`,
`--setconst` and `--setrange` options, which set respectively the value,
constness and range of model parameters.

The output is a single markup file which defines the model as well as the 
dataset if one was specified. A validation file is also produced if the 
`--validation-output` option was set: this contains information that can be
used to assess if the linearity assumption is valid for the model.
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import numpy as np
import json,yaml
import array
import math
import re
import ROOT
from fastprof import Serializable
from fastprof_import.tools import process_setvals, process_setranges, process_setconsts, fit, make_asimov, make_binned

from fastprof_import.wsreaders import WSReader

####################################################################################################################################

def make_parser() :
  parser = ArgumentParser("convert_ws.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-f", "--ws-file"          , type=str  , required=True    , help="Name of file containing the workspace")
  parser.add_argument("-w", "--ws-name"          , type=str  , default='modelWS', help="Name workspace object inside the specified file")
  parser.add_argument("-m", "--model-config-name", type=str  , default='mconfig', help="Name of model config within the specified workspace")
  parser.add_argument("-c", "--channels"         , type=str  , default=None     , help="Names of the model channels, in the form c1,c2,..., in the same order as the RooSimPdf components")
  parser.add_argument("-s", "--samples"          , type=str  , default=None     , help="Names of the model samples, in the form c1:s1:p1,..., with c1 a channel name, s1 the sample name, and p1 its normpar name")
  parser.add_argument(      "--default-sample"   , type=str  , default=None     , help="Names of the sample where the unassigned yields are stored (can be a regexp)")
  parser.add_argument("-b", "--binning"          , type=str  , default=None     , help="Binning used for unbinned models, in the form xmin:xmax:nbins[:log]~...")
  parser.add_argument("-e", "--epsilon"          , type=float, default=1        , help="Scale factor applied to uncertainties for impact computations")
  parser.add_argument("-p", "--setval"           , type=str  , default=''       , help="List of variable value changes, in the form var1=val1,var2=val2,...")
  parser.add_argument("-k", "--setconst"         , type=str  , default=''       , help="List of variables to set constant")
  parser.add_argument(      "--setfree"          , type=str  , default=''       , help="List of variables to set free")
  parser.add_argument("-r", "--setrange"         , type=str  , default=''       , help="List of variable range changes, in the form var1=[min1]:[max1],var2=[min2]:[max2],...")
  parser.add_argument("-d", "--data-name"        , type=str  , default=''       , help="Name of dataset object within the input workspace")
  parser.add_argument("-a", "--asimov"           , type=str  , default=None     , help="Perform an Asimov fit before conversion")
  parser.add_argument("-x", "--data-only"        , action="store_true"          , help="Only dump the specified dataset, not the model")
  parser.add_argument(      "--refit"            , type=str  , default=None     , help="Fit the model to the specified dataset before conversion")
  parser.add_argument(      "--rebin-data"       , type=int  , default=0        , help="Rebin the input data with the specified number of bins (0 for no rebinning)")
  parser.add_argument(      "--variations"       , type=str  , default=None     , help="Comma-separated list of NP variations, as par1=var1,...")
  parser.add_argument(      "--regularize"       , type=float, default=0        , help="Set loose constraints at specified N_sigmas on free NPs to avoid flat directions")
  parser.add_argument("-o", "--output-file"      , type=str  , required=True    , help="Name of output file")
  parser.add_argument(      "--output-name"      , type=str  , default=''       , help="Name of the output model")
  parser.add_argument(      "--digits"           , type=int  , default=7        , help="Number of significant digits in float values")
  parser.add_argument(      "--markup"           , type=str  , default='json'   , help="Output markup flavor (supported : 'json', 'yaml')")
  parser.add_argument("-t", "--packing-tolerance", type=float, default=None     , help="Level of precision for considering two impact values to be equal")
  parser.add_argument("-l", "--validation-output", type=str  , default=None     , help="Name of output file for validation data")
  parser.add_argument("-v", "--verbosity"        , type=int  , default=0        , help="Verbosity level")
  return parser

def run(argv = None) :
  """
  Main method in the script
  """
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  bins = []
  if options.binning is not None :
    try:
      binspecs = options.binning.split('~')
      if len(binspecs) == 0 : raise ValueError()
      for binspec in binspecs :
        add_last = False
        binspec_fields = binspec.split(':')
        if len(binspec_fields) not in (3,4) : raise ValueError()
        if len(binspec_fields) == 4 and binspec_fields[3] != 'log' : raise ValueError()
        if binspec_fields[2][-1] == '+' :
          add_last = True
          binspec_fields[2] = binspec_fields[2][:-1]
        nbins = int(binspec_fields[2])
        if add_last : nbins += 1 # linspace 'num' counts points and not intervals, so we need one more if we have the endpoint
        if len(binspec_fields) == 4 and binspec_fields[3] == 'log' :
          bins.extend(np.logspace(1, math.log(float(binspec_fields[1]))/math.log(float(binspec_fields[0])), nbins, add_last, float(binspec_fields[0])))
        else :
          bins.extend(np.linspace(float(binspec_fields[0]), float(binspec_fields[1]), nbins, add_last))
    except Exception as inst :
      print(inst)
      raise ValueError('Invalid bin specification %s : the format should be xmin:xmax:nbins[:log]' % options.binning)
    nbins = len(bins) - 1

  f = ROOT.TFile(options.ws_file)
  if not f or not f.IsOpen() :
    raise FileNotFoundError('Cannot open file %s' % options.ws_file)

  ws = f.Get(options.ws_name)
  if not ws :
    raise KeyError('Workspace %s not found in file %s.' % (options.ws_name, options.ws_file))

  if options.setval   != '' : process_setvals  (options.setval  , ws=ws)
  if options.setconst != '' : process_setconsts(options.setconst, ws=ws, const=True)
  if options.setfree  != '' : process_setconsts(options.setfree , ws=ws, const=False)
  if options.setrange != '' : process_setranges(options.setrange, ws=ws)

  if options.channels is not None :
    selected_channels = options.channels.split(',')
  else :
    selected_channels = None

  normpars = {}
  # Parse the sample specs. This should be in the form [channel1:]sample1:normpar1,...
  try:
    sample_specs = options.samples.replace(' ', '').replace('\n', '').split(',')
    normpar_names = {}
    for spec in sample_specs :
      if spec == '' : continue
      spec_names = spec.split(':')
      # If channel spec is missing, add '' (i.e. any channel)
      if len(spec_names) == 2 : spec_names = [ '' ] + spec_names
      normpar_names[(spec_names[0], spec_names[1])] = spec_names[2]
  except Exception as inst :
    print(inst)
    raise ValueError(f'Invalid sample normpar name specification {options.sample} : should be of the form [chan1:]samp1:par1,chan2:samp2:par2,...')
  for (channel_name, sample_name), normpar_name in normpar_names.items() :
    normpar = ws.var(normpar_name)
    if not normpar : # note normpar is None, since it is a nullptr (<cppyy.gbl.RooRealVar object at 0x(nil)>) which is not None)
      raise ValueError(f"Normalization parameter '{normpar_name}' not found in workspace (was for sample '{sample_name}' of channel '{channel_name}').")

    if not channel_name in normpars : normpars[channel_name] = {}
    normpars[channel_name][sample_name] = normpar
    if channel_name == '' :
      print(f'INFO: defined sample {sample_name} for all channels, with normpar {normpar.GetName()}.')
    else :
      print(f'INFO: defined sample {sample_name} for channel {channel_name}, with normpar {normpar.GetName()}.')

  validation_points = np.linspace(-5, 5, 21) if options.validation_output is not None else None

  reader = WSReader(ws, options.model_config_name, options.data_only, verbosity = options.verbosity, validation_points = validation_points)
  reader.process_workspace(options.data_name, options.asimov, normpars, options.rebin_data, selected_channels, bins,
                           default_sample = options.default_sample, epsilon = options.epsilon)
  reader.write_output(options.output_file, options.output_name, options.digits, options.packing_tolerance, markup = options.markup)

if __name__ == '__main__' : run()
