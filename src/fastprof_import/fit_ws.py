#! /usr/bin/env python

__doc__ = """
*Fit a ROOT workspace*

The script takes as input a ROOT workspace, performs a fit and stored the result
in a new workspace

The input workspace is specified using the `--ws-file` and `--ws-name`
options. The input dataset can be either observed data (`--data-file` and
`--data-name`) or an Asimov dataset (`--asimov`). For the latter, the POI
values are given as argument, and the NP values are taken from a fit to 
an observed dataset, if provided (and kept at their nominal values otherwise).
Prior to computations, the model can be adjusted using the `--setval`,
`--setconst` and `--setrange` options, which set respectively the value,
constness and range of model parameters.

The output is a ROOT file containing the refitted workspace.
"""

import os, sys, datetime
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import numpy as np
import math
import json
import ROOT

from fastprof_import.tools import process_setvals, process_setranges, process_setconsts, fit, make_asimov, make_binned

def make_parser() :
  parser = ArgumentParser("fit_ws.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-f", "--ws-file"          , type=str  , required=True    , help="Name of file containing the workspace")
  parser.add_argument("-w", "--ws-name"          , type=str  , default='modelWS', help="Name workspace object inside the specified file")
  parser.add_argument("-m", "--model-config-name", type=str  , default='mconfig', help="Name of model config within the specified workspace")
  parser.add_argument("-d", "--data-name"        , type=str  , default=''       , help="Name of dataset object within the input workspace")
  parser.add_argument("-a", "--asimov"           , action="store_true"          , help="Fit an Asimov dataset")
  parser.add_argument(      "--fit-options"      , type=str  , default=''       , help="RooFit fit options to use")
  parser.add_argument(      "--repeat"           , type=int  , default=0        , help="Number of fit repeats to perform if minimization fails.")
  parser.add_argument(      "--hesse"            , action="store_true"          , help="Evaluate covmat using HESSE")
  parser.add_argument(      "--binned"           , action="store_true"          , help="Use binned data")
  parser.add_argument(      "--input_bins"       , type=int  , default=0        , help="Number of bins to use when binning the input dataset")
  parser.add_argument("-p", "--setval"           , type=str  , default=''       , help="Variables to set, in the form var1=val1,var2=val2,...")
  parser.add_argument("-k", "--setconst"         , type=str  , default=''       , help="Variables to set constant")
  parser.add_argument(      "--setfree"          , type=str  , default=''       , help="Variables to set free")
  parser.add_argument(      "--restore-constness", action="store_true"          , help="When saving, restore constness to what it was in the initial workspace")
  parser.add_argument("-r", "--setrange"         , type=str  , default=''       , help="List of variable range changes, in the form var1=[min1]:[max1],var2=[min2]:[max2],...")
  parser.add_argument("-o", "--output-file"      , type=str  , required=True    , help="Name of output file")
  parser.add_argument(      "--hs3"              , action="store_true"          , help="Also output HS3 format")
  parser.add_argument("-v", "--verbosity"        , type=int  , default=0        , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  # 1. Load workspace and modify as specified
  # =========================================
  start_times = {}
  delta_times = {}
  start_times['file_open'] = datetime.datetime.now()
  print('== Opening file, current time', start_times['file_open'])

  f = ROOT.TFile.Open(options.ws_file)
  if not f or not f.IsOpen() :
    raise FileNotFoundError('Cannot open file %s' % options.ws_file)

  ws = f.Get(options.ws_name)
  if not ws : raise KeyError('Workspace %s not found in file %s.' % (options.ws_name, options.ws_file))

  delta_times['file_open'] = datetime.datetime.now() - start_times['file_open']
  print(f'== Opening file done, duration was {delta_times["file_open"].total_seconds()} seconds ({delta_times["file_open"]})')
  start_times['ws_setup'] = datetime.datetime.now()
  print('== Setting up workspace, current time', start_times['ws_setup'])

  if options.restore_constness :
    constness = { par.GetName() : par.isConstant() for par in ws.allVars() }

  if options.setval   != '' : process_setvals  (options.setval  , ws=ws)
  if options.setconst != '' : process_setconsts(options.setconst, ws=ws, const=True)
  if options.setrange != '' : process_setranges(options.setrange, ws=ws)

  mconfig = ws.obj(options.model_config_name)
  if not mconfig : raise KeyError('Model config %s not found in workspace.' % options.model_config_name)

  main_pdf = mconfig.GetPdf()
  pars = main_pdf.getParameters(mconfig.GetObservables())
  # pars = ws.allVars() # njpb useful in some cases
  ws.saveSnapshot('init_pars', pars)

  print('\n== Free parameters', flush=True)
  for par in pars :
    if par.isConstant() : continue
    par.Print()
  print('\n', flush=True)


  # 2. Get the data and refit as needed
  # ===================================

  delta_times['ws_setup'] = datetime.datetime.now() - start_times['ws_setup']
  print(f'== Setting up workspace done, duration was {delta_times["ws_setup"].total_seconds()} seconds ({delta_times["ws_setup"]})')
  start_times['data_setup'] = datetime.datetime.now()
  print('== Setting up dataset, current time', start_times['data_setup'])

  data = None
  if options.data_name != '' :
    data = ws.data(options.data_name)
    if not data :
      ds = [ d.GetName() for d in ws.allData() ]
      raise KeyError('Dataset %s not found in workspace. Available datasets are: %s' % (options.data_name, ', '.join(ds)))
  elif options.asimov :
    data = make_asimov(options.asimov, mconfig)

  if data is None :
    raise ValueError('Should specify an input dataset, using either the --data-name or --asimov argument.')

  # If we specified both, then it means an Asimov with NP values profiled on the observed
  if options.data_name != '' and options.asimov :
    print('=== Generating the main dataset as an Asimov, fitted as below')
    data = make_asimov(options.asimov, mconfig, main_pdf, data)

  if options.binned :
    unbinned_data = data
    rebinnings = {}
    if options.input_bins > 0 :
      obs_list = ROOT.RooArgList(mconfig.GetObservables())
      for i in range(0, obs_list.getSize()) : rebinnings[obs_list.at(i)] = options.input_bins
    data = make_binned(data, rebinnings)

  # 3. Perform the fit
  # ===================================

  delta_times['data_setup'] = datetime.datetime.now() - start_times['data_setup']
  print(f'== Setting up dataset done, duration was {delta_times["data_setup"].total_seconds()} seconds ({delta_times["data_setup"]})')
  start_times['fit'] = datetime.datetime.now()
  print('== Fitting dataset, current time', start_times['fit'])

  result = fit(main_pdf, data, repeat = options.repeat, hesse = options.hesse)
  ws.saveSnapshot('best_fit_pars', pars)
  nll  = main_pdf.createNLL(data).getVal()

  delta_times['fit'] = datetime.datetime.now() - start_times['fit']
  print(f'== Fitting dataset done, duration was {delta_times["fit"].total_seconds()} seconds ({delta_times["fit"]})')
  start_times['finalization'] = datetime.datetime.now()
  print('== Finalizing, current time', start_times['finalization'])

  results = {}
  results['nll'] = nll

  print(f'\n== Fit result: NLL = {nll} @ best-fit values:', flush=True)
  for par in pars :
    if par.isConstant() : continue
    par.Print()
    results[par.GetName()] = { 'value' : par.getVal(), 'error' : par.getError() }
  print('\n', flush=True)

  if options.restore_constness :
    for par in ws.allVars() :
      par.setConstant(constness[par.GetName()])

  output_file = options.output_file
  if output_file[-5:] == '.root' : output_file = output_file[:-5]
  print(f'\n== Writing output workspace to {output_file + '.root'}', flush=True)
  output = ROOT.TFile.Open(output_file + '.root', 'RECREATE')
  if not output or not output.IsOpen() :
    raise FileNotFoundError(f"Could not open output file {options.output_file}.")
  ws.Write()
  output.Close()

  if options.hs3 :
    print(f'== Writing output workspace in HS3 format to {output_file + '-hs3.root'}', flush=True)
    hs3_tool = ROOT.RooJSONFactoryWSTool(ws);
    hs3_tool.exportJSON(output_file + '-hs3.json')

  with open(output_file + '.json', 'w') as fd:
    json.dump(results, fd, ensure_ascii=True, indent=3)

  delta_times['finalization'] = datetime.datetime.now() - start_times['finalization']
  delta_times['total'] = datetime.datetime.now() - start_times['file_open']
  print(f'== Finalizing done, duration was {delta_times["finalization"].total_seconds()} seconds ({delta_times["finalization"]})')
  print(f'== Total fitting job duration was {delta_times["total"].total_seconds()} seconds ({delta_times["total"]})')

if __name__ == '__main__':
  run(sys.argv[1:])
