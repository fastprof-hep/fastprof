#! /usr/bin/env python

__doc__ = """
*Fit a model to a dataset*

Performs the fit of a model (defined using the `--model-file` argument)
to a dataset, supplied either as observed data (`--data-file` argument)
or an Asimov dataset (`--asimov`).

If a parameter hypothesis is specified (`--hypo` argument), the results
of the test of the hypothesis in the data is also shown.

Several options can be specified to account for non linear effects (`--iterations`)
or regularize the model (`--regularize`, `--cutoff`),
as described in the package documentation.
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from fastprof import Likelihood, POI, OptiMinimizer, QMuTildaCalculator, PlotPOIs, PlotNPs, PlotParams, pretty_dict
from fastprof_utils import make_llh, make_minimizer, make_hypos, set_pois
import matplotlib.pyplot as plt
import numpy as np
import json
import time

####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("fit_model.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"    , type=str  , required=True     , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"     , type=str  , default=''        , help="Name of markup file defining the dataset (optional, otherwise taken from model file)")
  parser.add_argument("-r", "--reparam"       , type=str  , default=None      , help="Specify a reparameterization applied to the model")
  parser.add_argument("-y", "--hypo"          , type=str  , default=None      , help="Parameter hypothesis to test")
  parser.add_argument("-o", "--output-file"   , type=str  , default=None      , help="Name of output file")
  parser.add_argument("-a", "--asimov"        , type=str  , default=None      , help="Use an Asimov dataset for the specified POI values (format: 'poi1=xx,poi2=yy'")
  parser.add_argument("-p", "--poi"           , type=str  , default=None      , help="Parameter values, in the form par1=val1[:min1:max1],par2=val2[:min2:max2],...")
  parser.add_argument(      "--method"        , type=str  , default=None      , help="Method to use for minimization (default: 'scalar' for 1D, 'L-BFGS-B' for >1D")
  parser.add_argument(      "--ftol"          , type=float, default=1E-5      , help="Minimization tolerance on the function value")
  parser.add_argument(      "--gtol"          , type=float, default=1E-5      , help="Minimization tolerance on the gradient value")
  parser.add_argument(      "--num-grad"      , action='store_true'           , help="Force the use of a numerical gradient computation")
  parser.add_argument(      "--exp-impacts"   , action='store_true'           , help="Use exponential NP impact")
  parser.add_argument("-i", "--iterations"    , type=int  , default=1         , help="Number of iterations to perform for NP computation")
  parser.add_argument(      "--regularize"    , type=float, default=None      , help="Set loose constraints at specified N_sigmas on free NPs to avoid flat directions")
  parser.add_argument(      "--cutoff"        , type=float, default=None      , help="Cutoff to regularize the impact of NPs")
  parser.add_argument(      "--all"           , action='store_true'           , help="Show all parameters, not just POIs")
  parser.add_argument("-s", "--error-samples" , type=int  , default=1000      , help="Number of samples used to compute errors")
  parser.add_argument(      "--plot-result"   , action='store_true'           , help="Plot the fitted model and data")
  parser.add_argument("-l", "--log-scale"     , action='store_true'           , help="Use log scale for plotting")
  parser.add_argument("-c", "--plot-channel"  , type=str  , default=None      , help="Name of channel to plot (default: the first one)")
  parser.add_argument("-t", "--show-timing"   , action='store_true'           , help="Enables printout of timing information")
  parser.add_argument("-v", "--verbosity"     , type = int, default=0         , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args()
  if not options :
    parser.print_help()
    return

  if options.output_file is not None and options.output_file.endswith('.json') : options.output_file = options.output_file[:-5]
  if options.show_timing : start_time = time.time()

  llh = make_llh(options)

  hypos = make_hypos(llh, options)
  if hypos is None :
    hypo = None
  elif len(hypos) > 1 :
    raise ValueError(f'ERROR : expected only one hypothesis, got {hypos}.')
  else :
    hypo = hypos[0] if len(hypo) == 1 else None

  opti = make_minimizer(llh, options)
  if options.show_timing : comp_start_time = time.time()
  result = opti.minimize()
  if options.show_timing : comp_stop_time = time.time()
  min_pois = opti.min_pois
  if result is None :
    print('Minimization failed, exiting.')
    return

  # Recompute everything -- information from the fit result is unreliable (using L-BGFS-B method)
  try :
    covmat = llh.covariance_matrix(opti.min_pois, min_pois)
    cormat = llh.correlation_matrix(covmat=covmat) if covmat is not None else None
    errors = llh.parabolic_errors(covmat=covmat, pois=min_pois) if covmat is not None else None
    nps = llh.nps(min_pois, with_errors=True)
  except np.linalg.LinAlgError as inst :
    print(inst)
    print('Warning: could not compute full covariance matrix, no errors will be reported.')
    covmat = None
    cormat = None
    errors = None
    nps = llh.nps(min_pois)
    for par in nps.values() : par['error'] = np.nan # change from None


  print(f'\n== Best-fit: nll = {opti.min_nll:.5f} @ parameter values')
  print(pretty_dict({ par : '%10g +/- %10g' % (min_pois[par], errors[par] if errors is not None else np.nan) for par in min_pois }, prefix = '  '))
  if options.verbosity > 0 :
    print(f'\n== NP values =')
    print(pretty_dict({ par : f"{nps[par]['value']: 9f} +/- {nps[par]['error']:8f}" for par in nps }, prefix = '  '))
  if cormat is not None and len(min_pois) > 1 :
    print('\n== Correlation matrix [%s]:' % ', '.join(opti.min_pois.keys()))
    print(cormat)

  if hypo is not None :
    calc = TMuCalculator(opti)
    lr_tmu = calc.compute_fast_q(hypo)
    tmu = lr_tmu.test_statistics['tmu']
    print('\n== Profile-likelihood ratio tmu = %g for hypothesis' % tmu, hypo)
    if len(model.pois) == 1 :
      poi = llh.pois[list(llh.pois)[0]]
      print('\n== Computing the q~mu test statistic')
      asimov_llh = llh.generate_asimov()
      calc = QMuTildaCalculator(opti.clone(asimov_llh))
      lr_qt = calc.compute_fast_q(hypo)
      print('best-fit %s = % g' % (poi.name, lr_qt.free_llh.pois[poi.name].value))
      print('tmu         = % g' % lr_qt.test_statistics['tmu'])
      print('q~mu        = % g' % lr_qt.test_statistics['q~mu'])
      print('pv          = % g' % lr_qt.pvs['pv'])
      print('cls         = % g' % lr_qt.pvs['cls'])

  if options.show_timing :
    stop_time = time.time()
    print("##           Setup time : %g s" % (comp_start_time - start_time))
    print("##     Computation time : %g s" % (comp_stop_time - comp_start_time))
    print("## Post-processing time : %g s" % (stop_time - comp_stop_time))

  if options.output_file is not None :
    output_file = options.output_file[:-5] if options.output_file[-5:] == '.json' else options.output_file
    output_data = {}
    output_data['min_nll'] = opti.min_nll
    output_data['POIs'] = {}
    for par in min_pois :
      output_data['POIs'][par] = {}
      output_data['POIs'][par]['best_fit_value'] = min_pois[par]
      output_data['POIs'][par]['uncertainty'] = errors[par] if errors is not None else None
    if cormat is not None :
      output_data['correlations'] = POI.unnumpy(cormat)
    output_data['NPs'] = {}
    for par in nps :
      output_data['NPs'][par] = nps[par]
    with open(output_file + '.json', 'w') as fd :
      json.dump(output_data, fd, ensure_ascii=True, indent=3)
    with open(output_file + '_pars.json', 'w') as fd :
      json.dump({ 'POIs' : min_pois, 'NPs' : nps }, fd, ensure_ascii=True, indent=3)
  if options.plot_result :
    plt.ion()
    plt.figure(1)
    llh.plot(min_pois, stack=True)
    if options.log_scale : plt.yscale('log')
    plt.savefig('%s_result.png' % options.output_file)


if __name__ == '__main__' : run()
