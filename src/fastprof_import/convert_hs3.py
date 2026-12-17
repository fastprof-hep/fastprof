#! /usr/bin/env python

__doc__ = """
*Convert a HS3 json or yaml file into fastprof markup format*

The script takes as input a pyhf JSON file, and converts the contents
into the definition file of a linear model.
"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys, re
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
  parser.add_argument("-p", "--pois"             , type=str  , default=''       , help="POIs to use, as poi1,poi2... [default: '', to use all POIs present]")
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
  user_pois = {}
  if options.pois != '' :
    user_poi_specs = options.pois.replace(' ', '').replace('\n', '').split(',')
    user_pois = [ par for par in analysis_pois if any([ re.fullmatch(spec, par) for spec in user_poi_specs ]) ]
  try:
    nominal_values = [ s['parameters'] for s in hs3['parameter_points'] if s['name'] == 'NominalParamValues' or s['name'] == 'default_values' ][0]
  except Exception :
    raise KeyError("ERROR: Could not find list of parameter nominal values. Looked for 'NominalParamValues' or 'default_values' in 'parameter_points', but neither is present.")
  nominal_pars = {}
  for par in nominal_values :
    spec = {}
    spec['name'] = par['name']
    spec['const'] = True if 'const' in par and par['const'] is True else False
    spec['max'] = par['max'] if 'max' in par else None
    spec['min'] = par['min'] if 'min' in par else None
    spec['value'] = par['value'] if 'value' in par else None
    nominal_pars[par['name']] = spec

  # Sometimes values are not given in default_values but are present in init_pars, so copy over from there as needed
  init_values = [ s['parameters'] for s in hs3['parameter_points'] if s['name'] == 'init_pars' ]
  if len(init_values) > 0 :
    for par in init_values[0] :
      if par['name'] not in nominal_pars :
        nominal_pars[par['name']] = { 'name' : par['name'], 'value' : None, 'const' : None, 'max' : None, 'min' : None }
      if nominal_pars[par['name']]['value'] is None :
        nominal_pars[par['name']]['value'] = par['value']
        nominal_pars[par['name']]['const'] = par['const']

  pois = {}
  nps = {}
  auxs = {} # the ones we need
  hs3_auxs = {}
  channels = []

  for par in poi_domain :
    if par['name'] not in analysis_pois or (user_pois != {} and par['name'] not in user_pois) : continue
    min_value = par['min'] if 'min' in par else nominal_pars[par['name']]['min'] if par['name'] in nominal_pars else -np.inf
    max_value = par['max'] if 'max' in par else nominal_pars[par['name']]['max'] if par['name'] in nominal_pars else +np.inf
    pois[par['name']] = { 'name' : par['name'], 'min_value' : min_value, 'max_value' : max_value, 'initial_value' : nominal_pars[par['name']]['value'] }
  for par in aux_domain :
    range_min = par['min'] if 'min' in par else nominal_pars[par['name']]['min'] if par['name'] in nominal_pars else -np.inf
    range_max = par['max'] if 'max' in par else nominal_pars[par['name']]['max'] if par['name'] in nominal_pars else +np.inf
    hs3_auxs[par['name']] = { 'name' : par['name'], 'min' : range_min, 'max' : range_max }
  for par in np_domain :
    if par['name'] in analysis_pois : continue # shouldn't happen, but does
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
    if 'edges' in binning :
      binning['nbins'] = len(binning['edges']) - 1
    elif 'nbins' in binning and 'min' in binning and 'max' in binning :
      binning['edges'] = np.linspace(binning['min'], binning['max'], binning['nbins'] + 1, endpoint = True)
    elif binning['nbins'] == 1 :
      return { 'obs': binning['name'], 'bins' : None }
    else :
      raise KeyError(f'Invalid binning {str(binning)}')
    return { 'obs' : binning['name'], 'bins' : [ { 'lo_edge' : binning['edges'][i], 'hi_edge' : binning['edges'][i+1] } for i in range(0, len(binning['edges']) - 1) ] }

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


  def add_constraint(modifier, use_normal : bool = False) :
    if 'constraint_name' not in modifier :
      print(f"Warning: cannot parse contraint '{modifier}', failing [TODO: implement fallbacks].")
      raise KeyError(f"ERROR: cannot parse contraint '{modifier}'")
    constraint_name = modifier['constraint_name']
    if not constraint_name in all_pdfs :
      raise KeyError(f"Constraint '{constraint_name}' is not defined.")
    dist = all_pdfs[constraint_name]
    if dist['type'] == 'gaussian_dist' :
      par = dist['mean']
      aux = dist['x']
      if par not in nps and par in hs3_auxs :
        par = dist['x']
        aux = dist['mean']
        # print(f"Warning: constraint '{constraint_name}' reverses the roles of the NP ({par}) and the aux. obs. ({aux}).")
      if aux not in auxs : auxs[aux] = hs3_auxs[aux]
      return add_gaussian(par, aux, dist['sigma'], constraint_name, use_normal)
    raise ValueError(f"Constraint '{constraint_name}' is of unsupported type '{dist['type']}'.")


  def add_gaussian(par_name, aux_name, sigma, constraint_name = None, use_normal : bool = False) :
    if constraint_name is None : constraint_name = aux_name
    if par_name not in nps  :
      print(f"Warning: skipping constraint '{constraint_name}' applied to unknown NP '{par_name}'.")
      return False
    if aux_name not in auxs :
      print(f"Warning: skipping constraint '{constraint_name}' uses unknown aux. obs. '{aux_name}'.")
      return False
    if nps[par_name]['constraint_name'] is not None :
      if nps[par_name]['constraint_name'] != constraint_name :
        print(f"Warning: parameter ''{par_name}' has multiple constraints, keeping the first one ({nps[par_name]['constraint_name']}).")
      return True
    print(f"INFO: matching NP '{par_name}' to aux. obs. '{aux_name}' with Gaussian width {sigma}.")
    if use_normal and  sigma != 1 :
      print(f"Warning: parameter ''{par_name}' should be normal-constrained, but has Gaussian width σ = {sigma}. Resetting this to 1.")
      sigma = 1
    nps[par_name]['aux_obs'] = aux_name
    nps[par_name]['constraint'] = sigma
    nps[par_name]['variation'] = sigma
    nps[par_name]['constraint_name'] = constraint_name # to check for duplicates later
    return True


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
          if modifier['type'] == 'normfactor' :
            par = modifier['parameter']
            if par not in pois and par not in nps : continue
            if nominal_pars[par]['const'] :
              sample['nominal_yields'] = [ y*nominal_pars[par]['value'] for y in sample['nominal_yields'] ]
            else :
              if 'norm' in sample :
                print(f"Warning: Sample {sample['name']} has multiple normfactors, {sample['norm']}, {par}, etc. Using {par} for now.")
              sample['norm'] = par
          elif modifier['type'] == 'normsys' :
            # See the pyhf introduction ("Modifiers and constraints" table, and equation above).
            # 'normsys' is the "Normalization unc." case which defines a single multiplicative modifier.
            # The associated constraint is already normal, so we just need to subtract 1 from the +1σ/-1σ variations to get the impacts.
            # In HS3, these come from the 'data' block of the modified, see below.
            # The associated constraint is just a normal, which we take from the list of PDFs (see add_contraint)
            impact = [ { "+1" : modifier['data']['hi'] - 1, "-1" : modifier['data']['lo'] - 1 } ]
            if options.verbosity > 2 :
              print(f'  Parameter {modifier['name']} of type {modifier['type']} : impact_up = {modifier['data']['hi']} -> {impact[0]['+1']}')
              print(f'            {modifier['name']} of type {modifier['type']} : impact_dn = {modifier['data']['lo']} -> {impact[0]['-1']}')
            if add_constraint(modifier, use_normal=True) : add_impact(channel, sample, modifier['parameter'], impact)
          elif modifier['type'] == 'histosys' :
            # See the pyhf introduction ("Modifiers and constraints" table, and equation above).
            # 'histosys' is the "Correlated Shape" case which defines an additive bin-by-bin correction, correlated across all bins.
            # So we just need to take the additive corrections for each bin, divie by the nominal bin contents to get an impact, subtract 1 and symmetrize.
            # In HS3, this again comes from the modifier itself ('data' block) so this is trivial
            # The associated constraint is again just a normal.
            impact = [ { "+1" : hi/y - 1, "-1" : lo/y - 1 } if y != 0 else { "+1" : 0, "-1" : 0 } \
                       for y, hi, lo in zip(nominal_yields, modifier['data']['hi']['contents'], modifier['data']['lo']['contents']) ]

            if options.verbosity > 2 :
              print(f'  Parameter {modifier['name']} of type {modifier['type']} :')
              print(f'    vars_up = {modifier['data']['hi']['contents']}')
              print(f'    nominal = {modifier['data']['lo']['contents']}')
              print(f'    vars_dn = {modifier['data']['lo']['contents']}')
              print('     -->')
              print(f'    impacts_up = {[ i['+1'] for i in impact ]}')
              print(f'    impacts_dn = {[ i['-1'] for i in impact ]}')
            if add_constraint(modifier, use_normal=True) : add_impact(channel, sample, modifier['parameter'], impact)
          elif modifier['type'] == 'shapesys' :
            # See the pyhf introduction ("Modifiers and constraints" table, and equation above).
            # 'shapesys' is the "Uncorrelated Shape" case which defines a multiplicative modifier separately for each bin. So we need a separate NP in each bin b.
            # Each NP then has a vector of impacts with only one non-zero entry, for the bin where it acts.
            # The impact is computed from the constraint, which is of the form Poisson(1/sb^2; par_b/sb^2)
            # where sb is short for sigma_b and par_b is the multiplicative modifier
            # This approximates to Gaus(1/sb^2; par_b/sb^2, sqrt(par_b/sb^2)) which simplifies to Gaus(1, par_b, sqrt(par_b)*sb)
            # This then boils down to Gaus(0, par_b - 1, sb) if we assume |par_b - 1| << 1. Finally we define our NP_b as (par_b-1)/sigma_b to get a normal constraint.
            # This means the original impact par_b*nominal becomes nominal*(1 + sigma_b*NP_b) and we just need to symmetrize sigma_b
            # In HS3, the 'parameters' block of the modified gives the list of NP names for each bin, and the 'data' block gives the sigmas, so this is rather simple.
            # Also interestingly, the constraint type seems to be a Gaussian, not Poisson -- so maybe our approximation is already applied in the workspace.
            # In any case we again need just a normal constraint.
            if modifier['constraint_type'] != 'Gauss' :
              print(f"Warning: shapesys modifier '{modifier['name']}' has a non-Gaussian constraint type '{modifier['constraint_type']}', conversion to SLLS may not work.")
            for b, (y, sigma) in enumerate(zip(modifier['parameters'], modifier['data']['vals'])) :
              impact = [ { "+1" :  sigma if b == b2 else 0,
                           "-1" : -sigma if b == b2 else 0 } for b2 in range(0, len(nominal_yields)) ]
              if options.verbosity > 2 :
                print(f'  Parameter {par_name} of type {modifier['type']} : impact = {sigma} on bin {b}')
              aux_name = 'aux_' + par_name
              if aux_name not in auxs :
                auxs[aux_name] = { 'name' : aux_name, 'min' : None, 'max' : None }
                nominal_pars[aux_name] = nominal_pars[par_name]
              if add_gaussian(par_name, aux_name, sigma = 1) : add_impact(channel, sample, par_name, impact)
          elif modifier['type'] == 'staterror' :
            # See the pyhf introduction ("Modifiers and constraints" table, and equation above).
            # 'staterror' is the "MC Stat. Uncertainty" case which defines a multiplicative modifier separately for each bin.
            # This is almost identical to the 'shapesys' case, except that the constraint is originally a Gauss(1, par_b, delta_b)
            # where delta_b is the Barlow-Beeston uncertainty for that bin (considering MC stat uncertainties in that bin for all samples together, not separately)
            # So we again define our NP as (par_b-1)/delta_b, except this now requires no approximations.
            # We still treat it separately from shapesys since HS3 provides the information in a different way: the NP names are again provided directly in
            # 'parameters', but now the constraint is given as a  Poisson (!).
            # A common implementation is to define this as Poisson(nom_b, tau_b*par_b) with nom_b=tau_b, which approximates to
            # Gaus(1, par_b, sqrt(par_b/tau_b)) ~ Gaus(1, par_b, 1/sqrt(tau_b))
            # This means we define the NP as (par_b - 1)*sqrt(tau_b), and the impact is par_b*nom = nom*(1 + NP/sqrt(tau)).
            # The problem is that this is typically defined as formulas in the workspace, so fishing out the correct value of tau is quite
            # complicated. Below we try a few likely guesses.
            if modifier['constraint_type'] != 'Poisson' :
              print(f"Warning: staterror modifier '{modifier['name']}' has a non-Poisson constraint type '{modifier['constraint_type']}', conversion to SLLS may not work.")
            for b, par_name in enumerate(modifier['parameters']) :
              tau_par_guesses = [ nom_par for nom_par in nominal_pars if re.fullmatch('nom.*' + par_name, nom_par) and nominal_pars[nom_par]['value'] is not None ]
              if len(tau_par_guesses) == 0 :
                print(f"Warning: ignoring staterror modifier '{par_name}' since no suitable uncertainty value was found in the model.")
                continue
              else :
                tau_val = nominal_pars[tau_par_guesses[0]]['value']
                sigma = 1/np.sqrt(tau_val)
                print(f"Info: matching staterror modifier '{par_name}' to nominal (tau) value {tau_par_guesses[0]} = {tau_val} ==> sigma = {sigma}.")
              impact = [ { "+1" :  sigma if b == b2 else 0,
                           "-1" : -sigma if b == b2 else 0 } for b2 in range(0, len(nominal_yields)) ]
              if options.verbosity > 2 :
                print(f'  Parameter {par_name} of type {modifier['type']} : impact = {sigma} on bin {b}')
              aux_name = 'aux_' + par_name
              if aux_name not in auxs :
                auxs[aux_name] = { 'name' : aux_name, 'min' : None, 'max' : None }
                nominal_pars[aux_name] = nominal_pars[par_name]
              if add_gaussian(par_name, 'aux_' + par_name, sigma = 1) : add_impact(channel, sample, par_name, impact)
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
