"""
Common functions for fastprof_utils/ scripts

"""

import re
from fastprof import Likelihood, POI, Expression, Model
import numpy as np


def process_setvals(setvals : str, model : Model, match_pois : bool = True, match_nps : bool = False,
                    check_val : bool = True, scale_np_values : bool = False, verbosity : int = 0) -> dict :

  """Parse a set of model parameter value assignments

  The input string is expected in the form
  par1=val1,par2=val2,...

  The return value is then the dict
  { "par1" : val1, "par2" : val2, ...}

  The assignments are parsed, and not applied to the model
  parameters (the values of which are not stored in the model)

  Exception are raised if the `parX` are not parameters of the
  model, or if the `valX` are not float values.

  Works on a Model, processing both POIs and NPs.

  Args:
    setvals : a string specifying parameter assignements
    model   : a statistical model containing the parameters

  Returns:
    the parsed POI assignments, as a dict in the form { par1 : val1, par2 : val2, ... }
  """
  par_dict = {}
  try:
    sets = [ a.split('=') for a in setvals.replace(' ', '').replace('\n', '').split(',') ]
  except Exception as inst :
    print(inst)
    raise ValueError(f"ERROR : invalid variable assignment specification '{setvals}'.")
  for (var, val) in sets :
    if match_pois :
      matching_pois = [ p for p in model.pois.keys() if re.fullmatch(var, p) ]
      if len(matching_pois) == 0 and not match_nps : raise ValueError("No POIs matching '%s' defined in model." % var)
    else : matching_pois = []
    if match_nps :
      matching_nps = [ p for p in model.nps.keys() if re.fullmatch(var, p) ]
      if len(matching_nps) == 0 and not match_pois : raise ValueError("No NPs matching '%s' defined in model." % var)
    else : matching_nps = []
    matching_all = matching_pois + matching_nps
    if len(matching_all) == 0 : raise ValueError("No parameters matching '%s' defined in model." % var)
    try :
      float_val = float(val)
    except ValueError as inst :
      if check_val : # if we're not checking, juste continue'
        print(inst)
        raise ValueError("Invalid numerical value '%s' in assignment to variable(s) '%s'." % (val, var))
    for var in matching_all :
      if match_nps and var in matching_nps and float_val is not None :
        par_val = model.nps[var].scaled_value(float_val) if scale_np_values else float_val
      else :
        par_val = None
      if verbosity > 1 : print(f'Read {var} = {par_val if par_val is not None else val} from command arguments')
      par_dict[var] = par_val if par_val is not None else val
  return par_dict


def process_values_spec(spec : str) :
  """Parse a set of model POI values

  The input string is expected in the form

  min1:max1[:vals1][:log1]+~min2:max2[:nvals2][:log2]+~...

  The return value is then the dict

  { "par1" : val1, "par2" : val2, ...}

  The assignments are parsed, and not applied to the model
  parameters (the values of which are not stored in the model)

  Exception are raised if the `parX` are not POIs of the
  model, or if the `valX` are not float values.

  Args:
    setvals : a string specifying parameter assignements
    llh     : a likelihood function containing the parameters

  Returns:
    list of the parsed parameter values 
  """
  values = []
  try:
    range_specs = spec.split('~')
    for range_spec in range_specs :
      range_fields = range_spec.split(':')
      if len(range_fields) == 1 :
        values.append(float(range_fields[0]))
        continue
      add_last = False
      if range_fields[2][-1] == '+' :
        add_last = True
        range_fields[2] = range_fields[2][:-1]
      nbins = int(range_fields[2])
      if len(range_fields) == 4 and range_fields[3] == 'log' :
        values.extend(np.logspace(1, math.log(float(range_fields[1]))/math.log(float(range_fields[0])), nbins, add_last, float(range_fields[0])))
      else :
        values.extend(np.linspace(float(range_fields[0]), float(range_fields[1]), nbins, add_last))
  except Exception as inst :
    print(inst)
    raise ValueError('Invalid value range specification %s : the format should be xmin[:xmax:nbins[:log]]~...~...' % spec)
  return values


def process_setval_list(spec : str, model : Model) -> dict :
  """Parse a set of parameter value assignments, each including multiple parameters.

  The input string is expected in the form

  par1=val1A,par2=val2A,...|par1=val1B,par2=val2B,...|...

  The return value is then the dict

  [ { "par1" : val1A, "par2" : val2A, ...}, { "par1" : val1A, "par2" : val2A, ...} ... ]

  The assignments are parsed, and not applied to the model
  parameters (the values of which are not stored in the model)

  Exception are raised if the `parX` are not POIs of the
  model, or if the `valX` are not parsable.
  
  The 'valX` specs can be either a float value, or a range in the form
  min1:max1[:nvals1][:log1]+~min2:max2[:nvals2][:log2]+~...
  where each ~-separated block specifies the range [min,max] with the specified
  `step` in linear or log scale. the `+` suffix specifies that the `max`
  endpoint should be included.
  
  If a range is specified, it is recursively expanded so that a list of assignments is
  returned.

  Args:
    spec  : a string specifying parameter assignements
    model : a model containing the parameters

  Returns:
    the parsed POI assignments, as a list of dicts in the form { par1 : val1, ... }
  """
  return process_setval_dicts([ process_setvals(spec, model, check_val=False) for spec in spec.split('|') ])
  
  
def process_setval_dicts(setval_dicts : list) -> dict :
  new_svds = []
  any_expanded = False
  for svd in setval_dicts :
    has_expanded = False
    this_svds = []
    this_new = {}
    for var, val in svd.items() :
      if not has_expanded :
        if isinstance(val, float) :
          this_new[var] = val
        else :
          newvals = process_values_spec(val)
          this_svds = [ {**this_new, var : newval } for newval in newvals ]
          has_expanded = True
          any_expanded = True
      else :
        for d in this_svds : d[var] = val
    if not has_expanded :
      new_svds.append(this_new)
    else :
      new_svds.extend(this_svds)
  if not any_expanded : return new_svds
  return process_setval_dicts(new_svds)


def process_pois(spec : str, llh : Likelihood, check_pois = True, set_pois = True, verbosity : int = 0) :
  """Parse a set of POI value+range assignments

  The input string is expected in the form

  par1=value1[:min1][:max1],par2=value2[:min2][:max2],...

  where either the `minX` or the `maxX` values can be omitted 
  to indicate open ranges. (the ':' separator should be kept
  if the min value is omitted and max kept)

  Args:
    spec  : a string specifying the parameter ranges
    llh   : a likelihood function containing the parameters
    check_pois : if True, check the parameters exist in model.
    set_pois : if True, apply the changes to the POIs, otherwise just parse
    verbosity : the verbosity of the output
  """
  pois = []
  try :
    sets = [ v.split('=') for v in spec.replace(' ', '').replace('\n', '').split(',') ]
    for (var, var_range) in sets :
      pass
  except Exception as inst :
    print(inst)
    raise ValueError(f"ERROR : invalid parameter range specification '{spec}', expecting 'par=value[:min][:max]'.")
  for (var, var_range) in sets :
    if check_pois : # if we check against the model, can also use regexp
       matching_pois = [ p for p in llh.pois.keys() if re.fullmatch(var, p) ]
    else :
       matching_pois = [ var ]
    if check_pois and len(matching_pois) == 0 :
      raise ValueError(f"Specification '{var}' does not match any POIs in the model. Available POIs are {chr(10).join(llh.pois)}")
    splits = var_range.split(':')
    if len(splits) > 3 or len(splits) == 0: raise ValueError(f"Invalid range specification '{var_range}' for parameters '{var}', expecting 'value[:min][:max]'.")
    if len(splits) == 1 : splits = splits * 3 # if we just got value, add same (min, max) => parameter will be fied at this value
    if len(splits) == 2 : splits = [''] + splits # if we just got a (min, max), add an empty value; initial value will not be changed
    value, minval, maxval = splits
    float_val = None
    float_minval = None
    float_maxval = None
    if value != '' :
      try :
        float_val = float(value)
      except ValueError as inst :
        raise ValueError(f"Invalid number '{val}' for the nominal value of variable '{var}'.")
      if set_pois :
        for poi in matching_pois :
          if verbosity > 1 : print(f'Setting initial value {poi} = {float_val}')
          llh.pois[poi].initial_value = float_val
    if minval != '' :
      try :
        float_minval = float(minval)
      except ValueError as inst :
        raise ValueError(f"Invalid number '{minval}' for the lower bound of variable '{var}'.")
      if set_pois :
        for poi in matching_pois :
          if verbosity > 1 : print(f'Setting lower bound {poi} >= {float_minval}')
          llh.pois[poi].min_value = float_minval
    if maxval != '' :
      try :
        float_maxval = float(maxval)
      except ValueError as inst :
        raise ValueError(f"Invalid number '{maxval}' for the upper bound of variable '{var}'.")
      if set_pois :
        for poi in matching_pois :
          if verbosity > 1 : print(f'Setting upper bound {poi} <= {float_maxval}')
          llh.pois[poi].max_value = float_maxval
    if not set_pois :
      for poi in matching_pois :
        pois.append(POI(poi, min_value=float_minval, max_value=float_maxval, initial_value=float_val))
  if not set_pois : return pois


def process_nps(spec : str, llh : Likelihood, check_nps = True, verbosity : int = 0) :
  """Parse a list of NP specifications

  The input string is expected in the form

  par1, par2, par3

  where each parX can be either the name of an NP or a regexp matching at least one NP

  Args:
    spec  : a string specifying the NPs
    llh   : a likelihood function containing the parameters
    check_nps : if True, check the parameters exist in model.
    verbosity : the verbosity of the output
  """
  nps = []
  specs = spec.replace(' ', '').replace('\n', '').split(',')
  for spec in specs :
    if check_nps : # if we check against the model, can also use regexp
      llh_nps = llh.np_values().keys()
      matching_nps = [ p for p in llh_nps if re.fullmatch(spec, p) ]
    else :
      matching_nps = [ spec ]
    if check_nps and len(matching_nps) == 0 :
      raise ValueError(f"Specification '{spec}' does not match any NPs in the model. Available POIs are {chr(10).join(llh_nps)}")
    nps.extend(matching_nps)
  return nps


def process_expressions(spec : str, llh : Likelihood, check_pois = True, verbosity : int = 0) :
  """Parse a set of Expression specifications

  The input string is expected in the form

  expr1=type1:data1,expr2=type2:data2,...

  where `data` specifies the expression, and depends on the type.

  Args:
    spec  : a string specifying the expressions
    llh   : a likelihood function to which the expression should be added
    verbosity : the verbosity of the output
  """
  exprs = []
  try:
    expr_specs = spec.replace(' ', '').replace('\n', '').split(',')
    for expr_spec in expr_specs :
      if expr_spec == '' : continue
      expr_dict = {}
      spec_name_def = expr_spec.split('=')
      if len(spec_name_def) != 2 : raise ValueError("Expected an expression in the form name=definition, got '%s'" % expr_spec)
      spec_name = spec_name_def[0]
      spec_def  = spec_name_def[1].split(':')
      if len(spec_def) == 1 :
        expr_dict = { 'name' : spec_name, 'type' : 'formula', 'formula' : spec_def[0] }
      elif spec_def[0] == 'linear_combination' :
        expr_dict = { 'name' : spec_name, 'type' : spec_def[0], 'coeffs' : {} }
        for pc_spec in spec_def[1].split('#') :
          par_name, coeff_str = pc_spec.split('*')
          expr_dict['coeffs'][par_name] = float(coeff_str)
      else :
        raise ValueError("Invalid expression type '%s'." % spec_def[0])
      expr = Expression.instantiate(expr_dict, load_data=True)
      exprs.append(expr)
  except Exception as inst :
    print(inst)
    raise ValueError('Invalid expression specification %s : should be of the form name1=type1:data1,...' % spec)
  return exprs
