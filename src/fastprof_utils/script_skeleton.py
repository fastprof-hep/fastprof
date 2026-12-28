from fastprof import Parameters, Model, Data, OptiMinimizer, Profiler, Raster, ParBound, POI, ProfileLikelihood, ReparamLikelihood, reparam_llh
from fastprof_utils import process_setval_list, process_setvals, process_pois
import importlib, os


def make_model(options) :
  use_exp_impacts = True if hasattr(options, 'exp_impacts') and options.exp_impacts == True else False
  model = Model.create(options.model_file, verbosity=options.verbosity, use_exp_impacts=use_exp_impacts)
  if model is None : raise ValueError('ERROR: No valid model definition found in file %s.' % options.model_file)
  print('INFO: Using model from file %s.' % options.model_file)
  if hasattr(options, 'regularize') and options.regularize is not None : model.set_gamma_regularization(options.regularize)
  if hasattr(options, 'cutoff')     and options.cutoff     is not None : model.cutoff = options.cutoff
  if hasattr(options, 'poi')        and options.poi        is not None : process_pois(options.poi, model, verbosity=options.verbosity)
  return model


def make_data(model, options) :
  if hasattr(options, 'data_file') and options.data_file :
    data = Data(model).load(options.data_file)
    if data == None : raise ValueError('ERROR: No valid dataset definition found in file %s.' % options.data_file)
    print('INFO: Using observed dataset from file %s.' % options.data_file)
  elif hasattr(options, 'asimov') and options.asimov is not None :
    try:
      sets = [ v.replace(' ', '').split('=') for v in options.asimov.split(',') ]
      sets_dict = { name : value for name, value in sets }
      data = model.generate_expected(sets_dict)
    except Exception as inst :
      print(inst)
      raise ValueError("ERROR: Cannot define an Asimov dataset from options '%s'." % options.asimov)
    print('INFO: Using Asimov dataset with POIs %s.' % str(sets))
  else :
    data = Data(model).load(options.model_file)
    if data == None : raise ValueError('No valid dataset definition found in file %s.' % options.data_file)
    print('INFO: Using observed dataset from file %s.' % options.model_file)
  return data


def make_minimizer(llh, options) :
  opti = OptiMinimizer(llh, verbosity=options.verbosity)
  if hasattr(options, 'method')   and options.method   is not None : opti.method   = options.method
  if hasattr(options, 'ftol')     and options.ftol     is not None : opti.ftol     = options.ftol
  if hasattr(options, 'gtol')     and options.gtol     is not None : opti.gtol     = options.gtol
  if hasattr(options, 'num_grad') and options.num_grad is True     : opti.force_num_grad = True
  return opti


def read_pois(poi_specs) :
  if not isinstance(poi_specs, list) :
    raise ValueError('ERROR: expected a list of POI specifications, got {poi_spec} instead.')
  pois = {}
  for poi_spec in poi_specs :
    try :
      poi = POI(poi_spec['name'])
      if 'description' in poi_spec : poi.description = poi_spec['description']
      if 'min_value' in poi_spec : poi.min_value = poi_spec['min_value']
      if 'max_value' in poi_spec : poi.max_value = poi_spec['max_value']
      if 'initial_value' in poi_spec : poi.initial_value = poi_spec['initial_value']
      if 'unit' in poi_spec : poi.unit = poi_spec['unit']
      pois[poi_spec['name']] = poi
    except :
      raise KeyError('ERROR: cannot build POI from invalid spec {poi_spec}')
  return pois


def module_from_file(name, filename) :
  spec = importlib.util.spec_from_file_location(name, filename)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def make_llh(options) :
  model = make_model(options)
  data = make_data(model, options)
  llh = ProfileLikelihood(data)
  if not hasattr(options, 'reparam') or options.reparam is None : return llh
  try :
    reparam_module = module_from_file('reparam', options.reparam)
    pois = read_pois(reparam_module.pois)
    reparam      = reparam_module.parameterization
    reparam_grad = reparam_module.jacobian if hasattr(reparam_module, 'jacobian') else None
    reparam_hess = reparam_module.hessian  if hasattr(reparam_module, 'hessian' ) else None
    if isinstance(reparam, dict) :
      return reparam_llh(llh, pois, reparam, llh.name + "_reparam_expr", 'Reparameterization of ' + llh.name)
    return ReparamLikelihood(llh.name + "_reparam", llh, pois, reparam, reparam_grad, reparam_hess, 'Reparameterization of ' + llh.name)
  except Exception as inst :
    raise ValueError(f'ERROR: cannot import reparameterization from module {options.reparam}, failed with exception {inst}')


def make_hypos(llh, options) :
  if not hasattr(options, 'hypos') : return None
  try :
    hypos = [ setval_dict for setval_dict in process_setval_list(options.hypos, llh) ]
  except Exception as inst :
    raise ValueError(f"Could not parse list of hypothesis values '{options.hypos}' : expected |-separated list of variable assignments, failed with exception {inst}.")
  return hypos


def set_pois(llh, options) :
  if options.poi is None : return
  try :
    process_pois(options.poi, llh, check_pois = True, set_pois = True, verbosity=options.verbosity)
  except Exception as inst :
    print(inst)
    raise ValueError("ERROR : invalid POI specification string '%s'." % options.poi)


def set_vals(model, data, options) :
  par_dict = {}
  if options.setval is not None :
    try :
      par_dict = process_setvals(options.setval, model, match_pois = True, match_nps = True)
    except Exception as inst :
      print(inst)
      raise ValueError("ERROR : invalid parameter specification string '%s'." % options.setval)
  pars = model.ref_pars.clone()
  for par, val in par_dict.items() :
    # NP values are taken to be unscaled (i.e. not pulls)
    print(f'Setting {par} = {val} [was {pars.get(par, unscaled=True)}]')
    pars.set(par, val, unscaled=True)
  if hasattr(options, 'profile') and options.profile :
    prof = Profiler(data)
    prof.profile(pars)
    pars = prof.min_pars.clone()
    print(f'Minimum @ parameter values : {prof.min_pars}')
    for par, val in par_dict.items() :
      if par not in model.nps : continue # shouldn't change anything...
      # NP values are taken to be unscaled (i.e. not pulls)
      print(f'Resetting {par} = {val} after profile [was {pars.get(par, unscaled=True)}]')
      pars.set(par, val, unscaled=True)
  return pars


def init_calc(calc, llh, options) :
  par_bounds = []
  if options.bounds :
    bound_specs = options.bounds.split(',')
    try :
      for spec in bound_specs :
        var_range = spec.split('=')
        range_spec = var_range[1].split(':')
        if len(range_spec) == 2 :
          par_bounds.append(ParBound(var_range[0], float(range_spec[0]) if range_spec[0] != '' else None, float(range_spec[1]) if range_spec[1] != '' else None))
        elif len(range_spec) == 1 :
          par_bounds.append(ParBound(var_range[0], float(range_spec[0]), float(range_spec[0]))) # case of fixed parameter
    except Exception as inst:
      print(inst)
      raise ValueError('Could not parse parameter bound specification "%s", expected in the form name1=[min]#[max],name2=[min]#[max],...' % options.bounds)

  for bound in par_bounds :
    print('Overriding bound %s by user-provided %s' % (str(calc.minimizer.bounds[bound.par]), str(bound)))
  calc.minimizer.set_pois(bounds=par_bounds)
  return par_bounds


def try_loading_results(llh, raster_file, options, hypos = None, name='scan') :
  try :
    raster = Raster(name, llh=llh)
    raster.load(raster_file)
  except FileNotFoundError :
    return None
  if options.overwrite :
    print("INFO: will recompute results and overwrite output file '%s' as requested." % raster_file)
    return None
  if hypos is not None :
    if len(raster.lrs) != len(hypos) :
      raise KeyError("ERROR : cannot load from file '%s' which defines %d hypotheses when we need %d, please remove the file or use the --overwrite option." % (raster_file, len(raster.lrs), len(hypos)))
    for hypo in hypos :
      match = next((loaded_hypo for loaded_hypo in raster.lrs if loaded_hypo == hypo), None)
      if match is None :
        raise KeyError("ERROR: data for hypothesis '%s' not found in file '%s', please remove the file or use the --overwrite option." % (str(hypo), raster_file))
  print("INFO: using cached results from file '%s'." % raster_file)
  return raster
