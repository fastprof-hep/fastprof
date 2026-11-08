#! /usr/bin/env python

__doc__ = """
*Convert a HS3 json or yaml file into fastprof markup format*

The script takes as input a pyhf JSON file, and converts the contents
into the definition file of a linear model.
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import numpy as np
import json,yaml
import array
import math
import ROOT
from fastprof_import.tools import process_setvals, process_setranges, process_setconsts, fit, make_asimov, make_binned

####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("convert_pyhf_json.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  #parser.add_argument("-f", "--input-file"       , type=str  , required=True    , help="Name of file containing the pyhf model")
  parser.add_argument("input_files"              , type=str  , nargs=1          , help="Name of file containing the pyhf model")
  parser.add_argument("-o", "--output-file"      , type=str  , required=True    , help="Name of output file")
  parser.add_argument("-a", "--analysis"         , type=str  , default=''       , help="Name analysis to use [default: '', the first one]")
  parser.add_argument(      "--markup"           , type=str  , default='json'   , help="Output markup flavor (supported : 'json', 'yaml')")
  parser.add_argument("-s", "--sym-same-sign"    , action="store_true"          , help="For same-sign impacts, use the average of impacts (and do not warn)")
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

  try :
    with open(options.input_files[0]) as fd :
      hs3 = json.load(fd)
  except Exception as inst :
    print(inst)
    raise ValueError("Could not load input file '%s', exiting.")
    sys.exit(1)

  central_value = {}

  analysis = None
  for a in hs3['analyses'] :
    if a['name'] == options.analysis or options.analysis == '' :
      analysis = a
      break
  if analysis is None :
    print(f"No analysis found with name '{options.analysis}', available ones are \n{chr(10).join([ a['name'] for a in hs3['analyses'] ])}")
    raise KeyError(f"Invalid analysis name ''{options.analysis}'.")

  # We use domains to identify POIs, NPs and Auxs
  try :
    poi_domain = [ d for d in hs3['domains'] if d['name'] == analysis['name'] + '_parameters_of_interest' ][0]['axes']
    np_domain  = [ d for d in hs3['domains'] if d['name'] == analysis['name'] + '_nuisance_parameters'    ][0]['axes']
    aux_domain = [ d for d in hs3['domains'] if d['name'] == analysis['name'] + '_global_observables'     ][0]['axes']
  except Exception as inst :
    print(inst)
    raise KeyError(f"Could not identify parameters for analysis '{analysis['name']}'")

  all_pdfs = { d['name'] : d for d in hs3['distributions'] }
  llh = [ l for l in hs3['likelihoods'] if l['name'] == analysis['likelihood']][0]
  dists_to_datas = { dist : data for dist, data in zip(llh['distributions'], llh['data']) }
  datas_to_dists = { data : dist for dist, data in zip(llh['distributions'], llh['data']) }
  llh_dists = { d['name'] : d for d in hs3['distributions'] if d['name'] in dists_to_datas }
  llh_datas = { d['name'] : d for d in hs3['data']          if d['name'] in datas_to_dists }

  analysis_pois = set(analysis['parameters_of_interest'])
  nominal_values = [ s for s in hs3['parameter_points'] if s['name'] == 'NominalParamValues'][0]['parameters']
  nominal_pars = {}
  for par in nominal_values :
    spec = {}
    spec['name'] = par['name']
    spec['const'] = True if 'const' in par and par['const'] is True else False
    spec['max'] = par['max'] if 'max' in par else None
    spec['min'] = par['min'] if 'min' in par else None
    spec['value'] = par['value'] if 'value' in par else None
    nominal_pars[par['name']] = spec

  pois = {}
  nps = {}
  auxs = {}
  channels = []

  for par in poi_domain :
    if par['name'] not in analysis_pois : continue
    min_value = par['min'] if 'min' in par else nominal_pars[par['name']]['min']
    max_value = par['max'] if 'max' in par else nominal_pars[par['name']]['max']
    pois[par['name']] = { 'name' : par['name'], 'min_value' : min_value, 'max_value' : max_value, 'initial_value' : nominal_pars[par['name']]['value'] }
  for par in aux_domain :
    range_min = par['min'] if 'min' in par else nominal_pars[par['name']]['min']
    range_max = par['max'] if 'max' in par else nominal_pars[par['name']]['max']
    auxs[par['name']] = { 'name' : par['name'], 'min' : range_min, 'max' : range_max }
  for par in np_domain :
    if nominal_pars[par['name']]['const']  : continue
    np_spec = { 'name' : par['name'] }
    np_spec['nominal_value'] = nominal_pars[par['name']]['value']
    np_spec['variation'] = 1
    np_spec['constraint'] = None
    np_spec['constraint_name'] = None
    np_spec['aux_obs'] = None
    nps[par['name']] = np_spec

  def make_bins(axes) :
    if len(axes) > 1 :
      raise ValueError('No support (yet) for unrolling bins in more than one dimension')
    binning = axes[0]
    if binning['nbins'] == 1 : return { 'obs': binning['name'], 'bins' : None }
    bin_edges = np.linspace(binning['min'], binning['max'], binning['nbins'] + 1, endpoint = True)
    return { 'obs' : binning['name'], 'bins' : [ { 'lo_edge' : bin_edges[i], 'hi_edge' : bin_edges[i+1] } for i in range(0, len(bin_edges) - 1) ] }

  def compute_symmetric_impact(channel, sample, index, modifier, imp) :
    # Symmetric case : { "+1" : -0.2, "-1" : +0.4 } ==> -0.3
    if imp["+1"]*imp["-1"] <= 0 :
      return (imp["+1"] - imp["-1"])/2
    # Now for the same-sign case (pathological systematics)
    if options.sym_same_sign : # option to ignore these issues and use the average
      return (imp["+1"] + imp["-1"])/2
    # default case: warn and take the max. This is better than the average for one-sided systematics, where the average would underestimate the effect on the side where
    # it is applied.
    location = f"sample '{sample}' of channel '{channel}', bin {index}"
    print(f"WARNING: +1σ and -1σ impacts ({imp["+1"]} and {imp["-1"]}) for '{modifier}' in {location} have the same sign, using the maximum {max(imp["+1"], -imp["-1"])}.")
    return max(imp["+1"], -imp["-1"])

  def add_impact(channel, sample, modifier, impact) :
    if not 'impacts' in sample : sample['impacts'] = {}
    impact = [ compute_symmetric_impact(channel['name'], sample['name'], b, modifier, imp) for b, imp in enumerate(impact) ]
    if len(impact) == 1 : impact = impact[0]
    if modifier in sample['impacts'] :
      prev_impact = sample['impacts'][modifier]
      if isinstance(impact, list) and not isinstance(prev_impact, list) : prev_impact = [ prev_impact ] * len(impact)
      if isinstance(prev_impact, list) and not isinstance(impact, list) : impact = [ impact ] * len(prev_impact)
      if isinstance(prev_impact, list) :
        impact = [ pi + ci for pi, ci in zip(prev_impact, impact) ]
      else :
        impact = prev_impact + impact
    sample['impacts'][modifier] = impact

  def add_constraint(modifier) :
    if 'constraint_name' not in modifier : return True
    constraint_name = modifier['constraint_name']
    if not constraint_name in all_pdfs :
      raise KeyError(f"Constraint '{constraint_name}' is not defined.")
    dist = all_pdfs[constraint_name]
    if dist['type'] == 'gaussian_dist' :
      par = dist['mean']
      aux = dist['x']
      if par not in nps and par in auxs :
        par = dist['x']
        aux = dist['mean']
        print(f"Warning: constraint '{constraint_name}' reverses the roles of the NP ({par}) and the aux. obs. ({aux}).")
      if par not in nps  : raise KeyError(f"Constraint '{constraint_name}' applied to unknown NP '{par}'.")
      if aux not in auxs : raise KeyError(f"Constraint '{constraint_name}' uses unknown aux. obs. '{aux}'.")
      if nps[par]['constraint_name'] is not None :
        if nps[par]['constraint_name'] != constraint_name :
          print(f"Warning: parameter ''{par}' has multiple constraints, keeping the first one ({nps[par]['constraint_name']}).")
        return True
      print(f"INFO: matching NP '{par}' to aux. obs. '{aux}' with Gaussian width {dist['sigma']}.")
      nps[par]['aux_obs'] = aux
      nps[par]['constraint'] = dist['sigma']
      nps[par]['variation'] = dist['sigma']
      nps[par]['constraint_name'] = constraint_name # to check for duplicates later
      return True
    raise ValueError(f"Constraint '{constraint_name}' is of unsupported type '{dist['type']}'.")


  for dist in llh_dists.values() :
    if dist['type'] != 'histfactory_dist' :
      raise ValueError(f'Unsupported distribution {dist['name']} of type {dist['type']}.')
    channel = {}
    try :
      channel['name'] = dist['name']
      binning = make_bins(dist['axes'])
      if binning['bins'] is None  :
        channel['type'] = 'bin'
      else :
        channel['type'] = 'binned_range'
        channel['bins'] = binning['bins']
        channel['obs_name'] = binning['obs']
      channel['samples'] = []
      for hs3_sample in dist['samples'] :
        if options.verbosity > 2 : print(f'** Channel {channel['name']}, sample {hs3_sample['name']}')
        sample = {}
        sample['name'] = hs3_sample['name']
        nominal_yields = hs3_sample['data']['contents']
        sample['nominal_yields'] = list(nominal_yields)
        for modifier in hs3_sample['modifiers'] :
          add_constraint(modifier)
          if modifier['type'] == 'normfactor' :
            par = modifier['parameter']
            if nominal_pars[par]['const'] :
              sample['nominal_yields'] = [ y*nominal_pars[par]['value'] for y in sample['nominal_yields'] ]
            else :
              if 'norm' in sample :
                raise ValueError(f"Sample {sample['name']} has multiple normfactors, {sample['norm']}, {par}, etc. This is not supported yet, aborting.")
              sample['norm'] = par
          elif modifier['type'] == 'normsys' :
            impact = [ { "+1" : modifier['data']['hi'] - 1, "-1" : modifier['data']['lo'] - 1 } ]
            if options.verbosity > 2 :
              print(f'  Parameter {modifier['name']} of type {modifier['type']} : impact_up = {modifier['data']['hi']} -> {impact[0]['+1']}')
              print(f'            {modifier['name']} of type {modifier['type']} : impact_dn = {modifier['data']['lo']} -> {impact[0]['-1']}')
            add_impact(channel, sample, modifier['parameter'], impact)
          elif modifier['type'] == 'histosys' :
            impact = [ { "+1" : hi/y - 1, "-1" : lo/y - 1 } for y, hi, lo in zip(nominal_yields,
                                                                                 modifier['data']['hi']['contents'],
                                                                                 modifier['data']['lo']['contents']) ]
            if options.verbosity > 2 :
              print(f'  Parameter {modifier['name']} of type {modifier['type']} :')
              print(f'    vars_up = {modifier['data']['hi']['contents']}')
              print(f'    nominal = {modifier['data']['lo']['contents']}')
              print(f'    vars_dn = {modifier['data']['lo']['contents']}')
              print('     -->')
              print(f'    impacts_up = {[ i['+1'] for i in impact ]}')
              print(f'    impacts_dn = {[ i['-1'] for i in impact ]}')
            add_impact(channel, sample, modifier['parameter'], impact)
          elif modifier['type'] == 'shapesys' or modifier['type'] == 'staterror' :
            for b, (y, sigma) in enumerate(zip(nominal_yields, modifier['data'])) :
              if y > 0 :
                impact = [ 
                  { "+1" : sigma/y if b == b2 and y != 0 else 0,
                    "-1" : -sigma/y if b == b2 and y !=0 else 0 } 
                  for b2 in range(0, len(nominal_yields)) ]
              par_name = '%s_bin%d' % (modifier['parameter'], b) if len(nominal_yields) > 1 else modifier['parameter']
              if options.verbosity > 2 :
                print(f'  Parameter {par_name} of type {modifier['type']} : impact = {modifier['data']} / {nominal_yields} = {impact}')
              add_impact(channel, sample, par_name, impact)
          else :
            raise ValueError(f"Unknown modifier type '{modifier['type']}' in channel '{hs3_channel['name']}'.")
          if options.verbosity > 3 : print(sample)
        channel['samples'].append(sample)
    except Exception as inst :
      print(inst)
      raise KeyError(f"ERROR: could not read model information for channel '{dist['name']}'.")
    channels.append(channel)

  fastprof_model = {}
  fastprof_model['name'] = llh['name']
  fastprof_model['POIs'] = list(pois.values())
  fastprof_model['NPs'] = list(nps.values())
  for par in fastprof_model['NPs'] : del par['constraint_name'] # this was for internal use here only
  if len(auxs) > 0 :
    fastprof_model['aux_obs'] = list(auxs.values())
  fastprof_model['channels'] = channels

  fastprof_data = {}
  fastprof_data['name'] = llh['name']
  fastprof_data['channels'] = []
  for data in llh_datas.values() :
    binning = make_bins(data['axes'])
    if binning['bins'] is None :
      fastprof_data['channels'].append({'name'   : datas_to_dists[data['name']],
                                        'counts' : data['contents'][0] })
    else :
      bin_data = [ { 'lo_edge' : b['lo_edge'], 'hi_edge' : b['hi_edge'], 'counts' : counts } for b, counts in zip(binning['bins'], data['contents']) ]

      fastprof_data['channels'].append({'name'     : datas_to_dists[data['name']],
                                        'obs_name' : binning['obs'],
                                        'bins'     : bin_data })
    if len(auxs) > 0 :
      fastprof_data['aux_obs'] = [ { 'name' : par['name'], 'value' : nominal_pars[par['name']]['value'] } for par in auxs.values() ]

  with open(options.output_file, 'w') as fd :
    sdict = {}
    sdict['model'] = fastprof_model
    if len(fastprof_data) > 0 :  sdict['data'] = fastprof_data
    if options.markup == 'json' : return json.dump(sdict, fd, ensure_ascii=True, indent=3)
    if options.markup == 'yaml' : return yaml.dump(sdict, fd, sort_keys=False, default_flow_style=None, width=10000)
    raise KeyError("Unknown markup flavor '%s',  so far only 'json' or 'yaml' are supported" % options.markup)

if __name__ == '__main__' : run()
