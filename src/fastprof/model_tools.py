"""
Utility classes for model manipulation:

* :class:`ModelMerger`: tool to combine multiple models into a single one.

* :class:`ChannelMerger`: tool to merge groups of model channels into a single
  multi-bin channel (useful for some models where bins spanning a range where
  defined as single bins, but can be better merged into a single `binned_range` channel)

* :class:`ModelReparam`: tool to reparameterize the model (define new model parameters
  expressions, replace expressions with new ones, etc.).

* :class:`NPPruner`: tool to simplify a model by pruning away nuisance parameters
  with small impacts.

* :class:`SamplePruner`: tool to simplify a model by pruning away samples with negligible
  expected event yields compared to other samples in the same channel.

* :class:`ParBound`: utility class defining the bounds of a fit parameter.
"""

import re
import math
import numpy as np
import itertools


from .params import Parameters
from .core  import Model, Data
from .likelihood import POI, Likelihood
from .norms import ExpressionNorm, FixedNorm
from .sample import Sample
from .channels  import SingleBinChannel, MultiBinChannel, BinnedRangeChannel


def counting_significance(nexp_sample : np.ndarray, nexp_total : np.ndarray) -> float :
  """Compute the significance value for a sample

  The function computes the `total significance` of the sample,
  the figure of merit used to decide whether to prune it or not.

  The total significance is computed as the sum in quadrature of
  per-bin significances (which is correct for expected significances).
  The per-bin values are in turn computed using the "Asimov" formula
  for significance.

  Args:
    nexp_sample : a 1D array containing the event yields for this sample
    nexp_total  : a 1D array containing the event yields for all the samples in the channe;
  Returns:
    the sample significance.
  """
  if np.min(nexp_total - nexp_sample) <= 0 : return np.inf
  return math.sqrt(max(np.sum(2*(nexp_total*np.log(nexp_total/(nexp_total - nexp_sample)) - nexp_sample)), 0))



# -------------------------------------------------------------------------
class ModelMerger :
  """Utility class to combine multiple models

  Provides functionality to merge multiple models into a single
  combined model. The class takes as input a list of models, and
  merges everything into the first one, which is modified in place.
  All the models should have the same number of POIs, NPs and samples,
  and distinct channels.

  Atttributes:
    target (Model) : the model into which the others
                     will be merged.
    models (list) : the list of models to merge
    verbosity (int) : the verbosity of the output
  """
  
  def __init__(self, models, verbosity : int = 0) :
    """Initialize the object

    Args:
      models : the list of models
      verbosity : the verbosity of the output
    """
    if len(models) == 0 :
      raise ValueError('Merging not possible: no models specified')
    self.target = models[0]
    self.models = models[1:]
    self.verbosity = verbosity


  def check(self) -> bool :
    """Perform checks on the merging inputs

    Checks that NPs are consistent and that
    channels don't overlap.

    Returns:
      True if the check is passed, False otherwise.
    """
    for i, model in enumerate(self.models) :
      for par_mod in model.nps.values() :
        if par_mod.name not in self.target.nps : continue
        par_ref = self.target.nps[par_mod.name]
        if par_mod.variation != par_ref.variation :
          print(f"ERROR: cannot merge model {model.name} at index {i} : NP ({par_mod.name}) has variation {par_mod.variation} where the reference has ({par_ref.variation}).")
          return False
        if par_mod.constraint != par_ref.constraint :
          print(f"ERROR: cannot merge model {model.name} at index {i} : NP ({par_mod.name}) has constaint {par_mod.constraint} where the reference has ({par_ref.constraint}).")
          return False
        if par_mod.aux_obs != par_ref.aux_obs :
          print(f"ERROR: cannot merge model {model.name} at index {i} : NP ({par_mod.name}) has aux_obs {par_mod.aux_obs} where the reference has ({par_ref.aux_obs}).")
          return False
      for channel_mod in enumerate(model.channels) :
        if channel_mod in self.target.channels :
          print(f"ERROR: cannot merge model {model.name} at index {i} : a channel with name ({channel_mod}) is already defined.")
          return False
    return True


  def merge(self) -> Model :
    """Perform the model merge

    Merges the models by concatenating the lists of channels,
    nominal yields and impacts.

    Returns:
      the merged Model
    """
    if not self.check() : return None
    for model in self.models :
      for poi in model.pois :
        if poi in self.target.pois :
          if self.verbosity > 0 : print(f"Warning: POI '{poi}' defined in multiple models, will keep the first instance.")
        else :
          if self.verbosity > 0 : print(f"Info: adding POI '{poi}'.")
          self.target.pois[poi] = model.pois[poi]
      for expr in model.expressions :
        if expr in self.target.expressions :
          if self.verbosity > 0 : print(f"Warning: expressions '{expr}' defined in multiple models, will keep the first instance.")
        else :
          if self.verbosity > 0 : print(f"Info: adding expression '{expr}'.")
          self.target.expressions[expr] = model.expressions[expr]
      for par in model.nps :
        if par in self.target.nps :
          if self.verbosity > 0 : print(f"Warning: NP '{par}' defined in multiple models, will keep the first instance.")
        else :
          if self.verbosity > 0 : print(f"Info: adding NP '{par}'.")
          self.target.nps[par] = model.nps[par]
      for obs in model.aux_obs :
        if obs in self.target.aux_obs :
          if self.verbosity > 0 : print(f"Warning: aux_obs '{obs}' defined in multiple models, will keep the first instance.")
        else :
          if self.verbosity > 0 : print(f"Info: adding aux_obs '{obs}'.")
          self.target.aux_obs[obs] = model.aux_obs[obs]
      for channel in model.channels :
        self.target.channels[channel] = model.channels[channel]
    self.target.set_internal_vars()
    return self.target



# -------------------------------------------------------------------------
class DataMerger :
  """Utility class to combine multiple datasets

  The functionality goes together with that of `ModelMerger`:
  the dataset is intended to be read by the merged model produced
  by the latter.

  Atttributes:
    target (Data) : the dataset into which the others
                     will be merged.
    datas (list) : the list of datasets to merge
    merged_model (Model) : the merged model
    verbosity (int) : the verbosity of the output
  """
  def __init__(self, datas, merged_model, verbosity : int = 0) :
    """Initialize the object

    Args:
      datas : the list of models
      merged_model : the merged model
      verbosity : the verbosity of the output
    """
    if len(datas) == 0 :
      raise ValueError('Merging not possible: no datasets specified')
    self.target = datas[0]
    self.datas = datas[1:]
    self.merged_model = merged_model
    self.verbosity = verbosity


  def merge(self) -> Data :
    """Perform the dataset merge

    Merges the datasets by concatenating the lists of channels

    Returns:
      the merged dataset
    """
    counts = np.concatenate( [ data.counts for data in self.datas ] )
    self.target.counts = np.concatenate ( [ self.target.counts, counts ] )
    aux_obs = np.zeros(len(self.merged_model.aux_obs))
    for i, obs in enumerate(self.merged_model.aux_obs) :
      # The first aux_obs all come from the first model
      if i < len(self.target.aux_obs) :
        aux_obs[i] = self.target.aux_obs[i]
        continue
      # After this, we have to look around
      for data in self.datas :
        if obs not in data.model.aux_obs : continue
        local_i = list(data.model.aux_obs).index(obs)
        aux_obs[i] = data.aux_obs[local_i]
    self.target.aux_obs = aux_obs
    return self.target


# -------------------------------------------------------------------------
class ChannelMerger :
  """Utility class to merge model channels

  Provides functionality to merge a group of channels into a single multi-bin
  channels. This is useful e.g. for channels which are effectively binned ranges
  but have been defined as a set of single-bin channels e.g. in pyhf.
  
  The merged channel can be either a BinnedRangeChannel or a MultiBinChannel,
  depending on cases. For a BinnedRangeChannel, the each bin in the merged channel
  should be associated with a range of an observable. These ranges are specified 
  by `obs_bins`, while `obs_name` and `obs_unit` specify the observable.

  Attributes:
    model (Model) : the model on which to operate.
    channels_to_merge (list) : list of names of channels to merge.
    merged_name (str) : name of the merged channel.
    obs_bins (list) : list of (lo, hi) pairs, defining the range of the observable
                      that is associated to each bin in the merged channel, for
                      a merge into a BinnedRangeChannel.
    obs_name (str) : name of the observable, for a merge into a BinnedRangeChannel.
    obs_unit (str) : unit of the observable, for a merge into a BinnedRangeChannel.
    verbosity (int) : the verbosity of the output
    merged_samples (dict) : internal dict of samples for the merged channel.
  """


  def __init__(self, model : Model, channels_to_merge : list, merged_name : str,
               obs_bins : list = None, obs_name : str = None, obs_unit : str = '',
               verbosity : int = 0) :
    """Initialize the object

    Args:
      model : the model on which to operate.
      channels_to_merge : list of names of channels to merge.
      merged_name : name of the merged channel.
      obs_bins : list of bin (lo, hi) values, for a merge into a BinnedRangeChannel.
      obs_name : name of the observable, for a merge into a BinnedRangeChannel.
      obs_unit : unit of the observable, for a merge into a BinnedRangeChannel.
      verbosity : the verbosity of the output
    """
    self.model = model
    self.channels_to_merge = channels_to_merge
    self.merged_name = merged_name
    self.obs_bins = obs_bins
    self.obs_name = obs_name
    self.obs_unit = obs_unit
    self.verbosity = verbosity
    self.merged_samples = {}


  def add_sample(self, sample) :
    """Internal function to add a new merged sample

    Adds one sample to the list of samples for the merged channel.
    (The merged channel needs to contain all the samples present
    in at least one of the channels to merge.)

    Args:
      sample : Sample object to add to the list
    """
    self.merged_samples[sample.name] = Sample(sample.name, sample.norm, sample.nominal_norm, sample.nominal_yields, sample.impacts)


  def check(self) -> bool :
    """Perform checks on the merging inputs

    Checks that a valid list of channels has been provided and
    in the process collect the list of 

    Returns:
      True if the check is passed, False otherwise.
    """
    if len(self.channels_to_merge) == 0 : 
      print('ERROR: cannot merge an empty list of channels')
      return False
    for channel in self.channels_to_merge[1:] :
      if channel not in self.model.channels :
        print("ERROR: unknown channel '%s'." % channel)
        return False   
    self.merged_samples = {}
    longest_channel = None
    for channel in self.channels_to_merge :
      chan = self.model.channels[channel]
      if isinstance(chan, BinnedRangeChannel) :
        print("ERROR: cannot cannot merge channel '%s' of binned range type." % chan.name)
        return False
      if longest_channel is None or len(chan.samples) > len(longest_channel.samples) :
        longest_channel = chan
    for sample in longest_channel.samples.values() : self.add_sample(sample)
    for channel in self.channels_to_merge :
      chan = self.model.channels[channel]
      for sample in chan.samples : 
        if sample not in self.merged_samples :
          self.add_sample(chan.samples[sample])
        else :
          merged_sample = self.merged_samples[sample]
          # Make sure all the NPs from all samples are listed, to avoid lookup errors later
          # the nominal yields are updated in merge below
          for par in chan.samples[sample].impacts :
            if par not in merged_sample.impacts : merged_sample.impacts[par] = 0
    return True


  def merge(self) -> Data :
    """Perform the channel merge

    Merges the channels specified in __init__ and returns
    a new likelihood where they are replaced by the merge.
    The new likelihood is a shallow copy of the original, except
    for the merged channel.

    Returns:
      the merged Model
    """
    if not self.check() : return None
    for merged_sample in self.merged_samples.values() :
      all_yields = []
      for channel in self.channels_to_merge :
        chan = self.model.channels[channel]
        if merged_sample.name in chan.samples :
          sample = chan.samples[merged_sample.name]
          all_yields.append(sample.nominal_yields/sample.nominal_norm*merged_sample.nominal_norm)
        else :
          all_yields.append(np.zeros(chan.nbins()))
      merged_sample.nominal_yields = np.concatenate(all_yields)
      for par in merged_sample.impacts :
        all_impacts = []
        for channel in self.channels_to_merge :
          chan = self.model.channels[channel]
          impact = [ 0 ]
          if merged_sample.name in chan.samples :
            sample = self.model.channels[channel].samples[merged_sample.name]
            if par in sample.impacts : impact = sample.impacts[par]
            if isinstance(impact, (int, float)) : impact = [ impact ]
          all_impacts.extend(impact)
        merged_sample.impacts[par] = list(itertools.chain(all_impacts))
    if self.obs_bins is None :
      merged_bins = []
      for channel in self.channels_to_merge :
        chan = self.model.channels[channel]
        if isinstance(chan, SingleBinChannel) :
          merged_bins.append(channel)
        elif isinstance(chan, MultiBinChannel) :
          merged_bins.extend(chan.bins)
    else :
      if len(self.obs_bins) != len(self.channels_to_merge) :
        print("ERROR: specified '%d' bins, was expecting the same as the number of channels, '%d'." % (len(self.obs_bins), len(self.channels_to_merge)))
        return None
      merged_bins = [ { 'lo_edge' : obs_bin[0], 'hi_edge' : obs_bin[1] } for obs_bin in self.obs_bins ]
    merged_channels = {}
    merged_added = False
    for channel in self.model.channels.values() :
      if channel.name not in self.channels_to_merge :
        merged_channels[channel.name] = channel
      elif not merged_added :
        if self.obs_bins is None :
          merged_channels[self.merged_name] = MultiBinChannel(self.merged_name, merged_bins, self.merged_samples)
        else :
          merged_channels[self.merged_name] = BinnedRangeChannel(self.merged_name, merged_bins, self.obs_name, self.obs_unit, self.merged_samples)    
        merged_added = True
    new_model = Model(self.model.name, self.model.pois, self.model.nps, self.model.aux_obs, merged_channels, self.model.expressions,
                      self.model.use_exp_impacts, self.model.variations, self.model.description, self.model.verbosity)
    new_data = merge_data(merged_model)
    return new_data
 

  def merge_data(self, merged_model : Model) -> Data :
    """Perform the channel merge for the data

    Returns a dataset where the channels are merged
    to match what was done on the model side

    Args:
      data : the original dataset (based on the original Model)
      merged_model : the merged model
    Returns:
      the merged data
    """
    if not self.check() : return None
    merged_counts = []
    merged_added = False
    for channel in self.model.channels :
      if channel not in self.channels_to_merge :
        merged_counts.extend(self.model.channel_n_exp(nexp=data.counts, channel=channel))
      elif not merged_added :
        for merged_channel in self.channels_to_merge : 
          merged_counts.extend(self.model.channel_n_exp(nexp=data.counts, channel=merged_channel))
        merged_added = True
    return Data(merged_model, merged_counts, data.aux_obs)



# -------------------------------------------------------------------------
class SampleMerger :
  """Utility class to merge model samples

  Provides functionality to merge a group of samples into a single one, within
  one or more channels. This is useful if one wants a coarser-grained description
  of the model, where multiple contribuutions are grouped together under a single
  normalization.

  The normalization of the merged sample must be provided manually. The nominal
  yields are summed (after scaling to the same nominal_norm), and the impacts
  are averaged.

  Attributes:
    model (Model) : the model on which to operate.
    samples_to_merge (list) : list of names of samples to merge.
    merged_name (str) : name of the merged sample.
    channels (list) : list of channels in which to operate
    verbosity (int) : the verbosity of the output
  """


  def __init__(self, model : Model, samples_to_merge : list, merged_name : str,
               merged_norm : str, channels : list = None, nominal_norm : float = None,
               verbosity : int = 0) :
    """Initialize the object

    Args:
      model : the model on which to operate.
      samples_to_merge : list of names of samples to merge.
      merged_name : name of the merged channel.
      merged_norm : the normalization of the merged sample, as a POI or expression name
      channels : list of channels in which to operate (if None, all channels)
      nominal_norm : the nominal norm of the merged sample (if None, take the one of the first sample to merge)
      verbosity : the verbosity of the output
    """
    self.model = model
    self.samples_to_merge = samples_to_merge
    self.merged_name = merged_name
    self.merged_norm = merged_norm
    self.channels = channels if channels is not None else list(self.model.channels.keys())
    self.nominal_norm = nominal_norm
    self.verbosity = verbosity


  def check(self) -> bool :
    """Perform checks on the merging inputs

    Checks that a valid list of samples has been provided

    Returns:
      True if the check is passed, False otherwise.
    """
    if len(self.samples_to_merge) == 0 :
      print('ERROR: cannot merge an empty list of samples')
      return False
    if len(self.channels) == 0 :
      print('ERROR: cannot merge an empty list of channels')
      return False
    for channel in self.channels :
      nbins = None
      if channel not in self.model.channels :
        print(f"ERROR: unknown channel '{channel}'.")
        return False
    try :
      self.merged_norm = float(self.merged_norm)
    except :
      pass
    if self.merged_norm not in self.model.pois and self.merged_norm not in self.model.expressions and not isinstance(self.merged_norm, (int, float)) :
      print(f"ERROR: provided sample normalization '{self.merged_norm}' is neither a model POI nor an expression.")
      return False
    return True


  def merge(self) -> Model :
    """Perform the sample merge

    Merges the samples specified in __init__ and returns
    a new model where they are replaced by the merged version.
    The new model is a shallow copy of the original, except
    for the merged samples

    Returns:
      the merged Model
    """
    if not self.check() : return None
    ref_vals = self.model.real_vals(self.model.ref_pars)
    samples_to_merge = {}
    merged_samples = {}
    for channel in self.channels :
      samples = self.model.channels[channel].samples
      # Some samples may not exist for all channels (e.g. had been pruned). If so, don't consider them here. Also skip completely if there are no samples at all.
      samples_to_merge[channel] = [ sample for sample in self.samples_to_merge if sample in samples ]
      if len(samples_to_merge[channel]) == 0 : continue
      nominal_norm = self.nominal_norm
      if nominal_norm is None :
        nominal_norm = samples[samples_to_merge[channel][0]].nominal_norm
      merged_yields = np.sum(np.array([ samples[sample].yields(ref_vals)*nominal_norm/samples[sample].nominal_norm for sample in samples_to_merge[channel] ], dtype=float), axis=0)
      merged_nps = sorted(set().union(*[ samples[sample].impacts.keys() for sample in samples_to_merge[channel] ]))
      merged_impacts = {}
      for par in merged_nps :
        merged_impacts[par] = np.sum(np.array([ samples[sample].impact(par)*samples[sample].yields(ref_vals)*nominal_norm/samples[sample].nominal_norm/merged_yields for sample in samples_to_merge[channel] ], dtype=float), axis=0)
      if self.verbosity > 0 :
        print(f"In channel '{channel}': merging into '{self.merged_name}' with norm '{self.merged_norm}', norminal = {nominal_norm}, total yield = {np.sum(merged_yields)}")
      if self.verbosity > 1 :
        for sample in samples_to_merge[channel] :
          print(f"- {sample} : norm {samples[sample].norm}, nominal = {samples[sample].nominal_norm}, total yield = {np.sum(samples[sample].nominal_yields)}")
      norm = FixedNorm(self.merged_norm) if isinstance(self.merged_norm, (int, float)) else ExpressionNorm(self.merged_norm)
      merged_samples[channel] = Sample(self.merged_name, norm, nominal_norm=nominal_norm,
                                      nominal_yields=merged_yields, impacts=merged_impacts)
      # for sample in samples_to_merge[channel] :
      #   s = self.model.channels[channel].samples[sample]
      #   print('njpbI', s.name, s.nominal_norm, s.nominal_yields, s.impact('ATLAS_lumi_run2'))
      # print('njpbM', merged_sample.name, merged_sample.nominal_norm, merged_sample.nominal_yields, merged_sample.impact('ATLAS_lumi_run2'))
    if self.verbosity > 1 :
      print('Creating merged channels')
    merged_channels = {}
    for channel_name, channel in self.model.channels.items() :
      if not channel_name in merged_samples :
        merged_channels[channel_name] = channel
        continue
      merged_channel = channel.clone()
      merged_sample = merged_samples[channel_name]
      samples = {}
      for sample_name, sample in merged_channel.samples.items() :
        if sample_name not in samples_to_merge[channel_name] :
          samples[sample_name] = sample
        elif sample_name == samples_to_merge[channel_name][0] :
          samples[merged_sample.name] = merged_sample
        else :
          continue
      merged_channel.samples = samples
      merged_channels[channel_name] = merged_channel
    if self.verbosity > 1 :
      print('Creating merged model')
    merged_model = Model(self.model.name, self.model.pois, self.model.nps, self.model.aux_obs, merged_channels, self.model.expressions,
                         self.model.use_exp_impacts, self.model.variations, self.model.description, self.verbosity)
    merged_model.verbosity = self.model.verbosity # Do it later to avoid printouts in the command above
    return merged_model


# -------------------------------------------------------------------------
class ModelReparam :
  """Utility class to reparameterize a model

  Provides functionality to add and remove model POIs and expressions,
  and propagate these changes to the existing expressions and to the
  normalization terms of the model samples.

  Atttributes:
    model (Model) : the model on which to act
    verbosity (int) : the verbosity of the output
  """
  
  def __init__(self, model, verbosity : int = 0) :
    """Initialize the object

    Args:
      model (Model) : the model on which to act
      verbosity (int) : the verbosity of the output
    """
    self.model = model
    self.verbosity = verbosity


  def add_pois(self, new_pois : list) :
    """Add new POIs to the model

    Args:
      new_pois : list of :class:`ModelPOI` objects to add to the model
    """
    for poi in new_pois :
      if poi.name in self.model.pois : 
        raise KeyError("Cannot add POI '%s' to model, a POI with that name is already defined." % poi.name)
      if self.verbosity > 0 : print("Adding POI '%s'." % str(poi))
      self.model.pois[poi.name] = poi
    self.model.set_internal_vars() # update reference POI values


  def add_expressions(self, new_expressions : list) :
    """Add new Expressions to the model

    Args:
      new_expressions : list of :class:`Expression` objects to add to the model
    """
    for expr in new_expressions :
      if expr.name in self.model.expressions : 
        raise KeyError("Cannot add expression '%s' to model, an expression with that name is already defined." % expr.name)
      if self.verbosity > 0 : print("Adding expression '%s = %s'." % (expr.name, str(expr)))
      self.model.expressions[expr.name] = expr


  def update_norms(self, new_norms : dict) :
    """Update normalization terms

    The norms as provided as a dict mapping (channel_spec, sample_spec)
    pairs to :class:`Norm` objects.
    The `channel_spec` and `sample_spec` are strings specifying which channel(s) and sample(s)
    should be assigned the new norm, and can contain wildcards

    Args:
      new_norms : dict mapping (channel_spec, sample_spec) pairs to :class:`Norm` objects.
    """
    ref_vals = self.model.real_vals(self.model.ref_pars)
    for channel in self.model.channels.values() :
      for sample in channel.samples.values() :
        matching_norms = []
        for (channel_spec, sample_spec), norm in new_norms.items() :
          try :
            if re.fullmatch(channel_spec, channel.name) and re.fullmatch(sample_spec, sample.name) : matching_norms.append(norm)
          except Exception as inst :
            print(inst)
            raise ValueError("ERROR: invalid channel specification '%s' or sample specification '%s'." % (channel_spec, sample_spec)) 
        if len(matching_norms) == 0 : continue
        if len(matching_norms) > 1 :
          raise KeyError("Sample '%s' of channel '%s' matches multiple new normalization entries : \n %s" % (sample.name, channel.name, '\n'.join([str(norm) for norm in matching_norms])))
        if self.verbosity > 0 : print("Replacing normalization '%s' -> '%s' in sample '%s' of channel '%s'." % (str(sample.norm), str(matching_norms[0]), sample.name, channel.name))
        # fix nominal values
        if self.verbosity > 1 : print("Adjusting nominal yields to account change of nominal norm (old=%g, new=%g)" % 
                                      (sample.nominal_norm, matching_norms[0].value(ref_vals)))
        sample.nominal_yields = sample.nominal_yields/sample.nominal_norm*matching_norms[0].value(ref_vals)
        sample.norm = matching_norms[0]


  def remove_pois(self, poi_names : list, values : dict = {}) :
    """Remove POIs from the model

    The POIs are removed from the list of model POIs, and
    also from the model expressions.
    They are replaced with a numerical value in each of these.
    A value must be provided for each POI to remove.

    Args:
      poi_names : list of names of POIs to remove
      values : dict of {name :value } pairs providing the values
               with which to replace each POI.
    """
    selected_names = []
    for poi_name in poi_names :
      if poi_name in self.model.pois :
        selected_names.append(poi_name)
      else :
        new_names = [ par_name for par_name in self.model.pois if re.fullmatch(poi_name, par_name) ]
        if len(new_names) == 0 :
          raise KeyError("Cannot remove POIs with specification '%s' from model, as no matching POI is defined." % poi_name)
        selected_names.extend(new_names)
    expressions_to_remove = []
    expression_values = {}
    for selected_name in selected_names :
      if self.verbosity > 0 : print("Removing POI '%s'." % selected_name)
      if not selected_name in self.model.expressions : # if we just replaced this POI by an expression, leave the norms as they are
        self.remove_from_norms(selected_name, values)
      for expr in self.model.expressions.values() :
        value = expr.replace(selected_name, values[selected_name] if selected_name in values else None, self.model.reals())
        if value != expr : # this is a numerical value, for when the expression has become trivial
          expressions_to_remove.append(expr.name)
          expression_values[expr.name] = value.val
      self.model.pois.pop(selected_name)
    self.remove_expressions(expressions_to_remove, expression_values)
    self.model.set_internal_vars() # update reference POI values


  def remove_expressions(self, expr_names : list, values : dict = {}) :
    """Remove Expressions from the model

    The expressions are removed from the list of model expressions, and
    also from other model expressions. A replacement
    value for the expression must be provided in each case

    Args:
      expr_names : list of names of POIs to remove
      values : dict of {name :value } pairs providing the values
               with which to replace each expression.
    """
    selected_names = []
    for expr_name in expr_names :
      if expr_name in self.model.expressions :
        selected_names.append(expr_name)
      else :
        new_names = [ par_name for par_name in self.model.expressions if re.match(expr_name, par_name) ]
        if len(new_names) == 0 :
          raise KeyError("Cannot remove POIs with specification '%s' from model, as no matching POI is defined." % expr_name)
        selected_names.extend(new_names)
    for selected_name in selected_names :
      if self.verbosity > 0 : print("Removing expression '%s'." % selected_name)
      expr = self.model.expressions.pop(selected_name)
      self.remove_from_norms(expr.name, values)


  def remove_from_norms(self, name : str, values : dict = {}) :
    """Remove POIs and Expressions from the normalization terms

    The POIs and expressions are removed from normalization
    terms of each sample where they enter. They are replaced with
    a numerical value that must be provided in each case.
    Args:
      names : list of names of POIs and expressions to remove
      values : dict of {name :value } pairs providing the values with which to replace each POI or expression.
    """
    for channel in self.model.channels.values() :
      for sample in channel.samples.values() :
        if isinstance(sample.norm, ExpressionNorm) and sample.norm.expr_name == name :
          if name in values :
            sample.norm = FixedNorm()
            sample.nominal_yields = sample.nominal_yields*values[name]
            if self.verbosity > 0 :
                print("Using %s=%g replacement in the normalization of sample '%s' of channel '%s'." % (name, values[name], sample.name, channel.name))
          else :
            raise KeyError("Cannot remove '%s' as it is used to normalize sample '%s' of channel '%s'. Please provide a numerical value to use as a replacement." % (name, sample.name, channel.name))



# -------------------------------------------------------------------------
class NPPruner :
  """Utility class to prune away model NPs

  Evaluates the impact of individual NPs in the model,
  and removes the ones with max impact below a given
  threshold (taking the maximum over all model bins).
  
  The pruning in principle reduces the size and complexity of the model,
  and therefore loading time, computation time and markup file size, 
  while not changing significantly the results.
  The pruning threshold should however be carefully tuned to ensure
  correct behavior.

  Atttributes:
    model (Model) : the model on which to act
    verbosity (int) : the verbosity of the output
  """
  
  def __init__(self, model, verbosity : int = 0) :
    """Initialize the object

    Args:
      model (Model) : the model on which to act
      verbosity (int) : the verbosity of the output
    """
    self.model = model
    self.verbosity = verbosity


  def prune(self, min_impact : float = 1E-3) :
    """Perform the pruning

    Args:
      min_impact : the impact threshold below which NPs are pruned
    Returns:
      the pruned model
    """
    pruned_nps = []
    for i, par_name in enumerate(self.model.nps) :
      if np.amax(self.model.impacts[:,:,i]) < min_impact and np.amin(self.model.impacts[:,:,i]) > -min_impact :
        pruned_nps.append(par_name)
        if self.verbosity > 0 : print("Pruning away nuisance parameter '%s'." % par_name)
    for channel in self.model.channels.values() :
      for sample in channel.samples.values() :
        for pruned_np in pruned_nps : 
          if pruned_np in sample.impacts : sample.impacts.pop(pruned_np)
    return self.remove_nps({ par : None for par in pruned_nps })


  def remove_nps(self, par_values : dict, clone_model : bool = False, unscaled_values : bool = False) :
    """Remove NPs from the model

    The specified NPs are removed from the list of model NPs.
    The NP are replaced with a user-specified value, so the 
    nominal event yields for all samples are also adjusted to account for
    the difference wrt the nominal NP values for which they were computed.
    The NPs are also removed from normalization terms and model expressions
    (still WIP, see below).

    TODO: handle NPs in expressions as well

    Args:
      par_values : NPs to remove, as a { name_spec: value } dict. name_spec can contain wildcards.
                   The values should be scaled (i.e. in pull form), unless the unscaled_values flag is passed
      clone_model : if `True`, a cloned model is produced. If `False` (default), the model is pruned in situ
      unscaled_values : if `True`, specifies that par_values contains unscaled values (i.e. original NP values, not scaled pulls)
    Returns:
      the pruned model
    """
    model = self.model.clone(set_internal_vars=False, name=self.model.name + '_pruned') if clone_model else self.model
    pars = model.ref_pars.clone()
    ref_vals = model.real_vals(pars)
    removed = {}
    nexp0 = model.n_exp(pars)
    for np_name in par_values :
      if np_name in model.nps :
        selected_names = [ np_name ]
      else :
        selected_names = [ par_name for par_name in model.nps if re.fullmatch(np_name, par_name) ]
        if len(selected_names) == 0 :
          raise KeyError("Cannot remove NP '%s' from model, no matching NP is defined." % np_name)
      for selected_name in selected_names :
        par = model.nps[selected_name]
        if par.name in par_values and par_values[par.name] is not None :
          par_value = par_values[par.name]
        else :
          par_value = 0 if not unscaled_values else par.nominal_value
        pars.set(par.name, par_value, unscaled=unscaled_values)
        if self.verbosity > 0 : print(f"Applying {par.name} = {pars.get(par.name)} (unscaled: {pars.get(par.name, unscaled=True)})")
        removed[par.name] = pars.get(par.name, unscaled=True)
    nexp = model.n_exp(pars)
    if self.verbosity > 1 : print('Old pars :\n', model.ref_pars)
    if self.verbosity > 1 : print('New pars :\n', pars)
    for channel in model.channels.values() :
      for s, sample in enumerate(channel.samples.values()) :
        if self.verbosity > 1 : print("Applying changes to the nominal yields of sample '%s' of channel '%s'." % (sample.name, channel.name))
        if self.verbosity > 2 : print('Old yields :\n', sample.nominal_yields)
        # TODO: should also replace by its value in complex expressions.
        if isinstance(sample.norm, ExpressionNorm) and sample.norm.expr_name in removed :
          if self.verbosity > 0 :
            print(f"Replacing {sample.norm.expr_name} = {model.nps[sample.norm.expr_name].nominal_value} in normalization of sample '{sample.name}' of channel '{channel.name}'.")
          # This is counterintuitive but correct: we are removing NPs, which have their effect implemented in the nexp computation -- including
          # those coming from the norm. To avoid double-counting, the norm itself is therefore kept at its nominal.
          sample.norm = FixedNorm(model.nps[sample.norm.expr_name].nominal_value)
        for par_name in removed : 
          if par_name in sample.impacts : sample.impacts.pop(par_name)
        norm_yields  = model.channel_n_exp(nexp=nexp , channel=channel.name, sample=sample.name)
        norm_yields0 = model.channel_n_exp(nexp=nexp0, channel=channel.name, sample=sample.name)
        sample.nominal_yields = norm_yields/norm_yields0*sample.nominal_yields
        if self.verbosity > 2 : print('New yields :\n', sample.nominal_yields)
    for par_name in removed :
      if model.nps[par_name].aux_obs : model.aux_obs.pop(model.nps[par_name].aux_obs)
      model.nps.pop(par_name)
    model.set_internal_vars()
    return model


      
# -------------------------------------------------------------------------
class SamplePruner :
  """Utility class to prune away model samples

  Evaluates the contribution of individual samples in a channel, and
  prunes away the samples with negligible contributions. 
  The figure of merit is the `total significance` of the sample yields 
  over the rest of the channel samples.
  
  The pruning in principle reduces the size and complexity of the model,
  and therefore loading time, computation time and markup file size, 
  while not changing significantly the results.
  The pruning threshold should however be carefully tuned to ensure
  correct behavior.

  Atttributes:
    model (Model) : the model on which to act
    verbosity (int) : the verbosity of the output
  """
  
  def __init__(self, model, verbosity : int = 0) :
    """Initialize the object

    Args:
      model (Model) : the model on which to act
      verbosity (int) : the verbosity of the output
    """
    self.model = model
    self.verbosity = verbosity


  def prune(self, min_signif : float = 1E-3, method = 'merge_existing') -> Model :
    """Perform the pruning

    Args:
      min_signif : the significance threshold below which samples are pruned
    method : can be 'merge_existing' (merge into the lowest-Z sample), 'merge_together' (merge pruned sample into a single one) or 'prune' (just remove)
    Returns:
      the pruned model
    """
    changed = False
    ref_vals = self.model.real_vals(self.model.ref_pars)
    for channel in self.model.channels.values() :
      total_yields = np.zeros(channel.nbins())
      for sample in channel.samples.values() :
        total_yields += sample.yields(ref_vals)
      to_keep = {}
      to_remove = []
      for sample in channel.samples.values() :
        z = counting_significance(sample.yields(ref_vals), total_yields)
        if z < min_signif :
          to_remove.append(sample.name)
          if self.verbosity > 0 :
            print(f"Pruning away sample '{sample.name}' in channel '{channel.name}', significance = {z} < {min_signif}.")
          changed = True
        else :
          to_keep[sample.name] = z
          if self.verbosity > 1 :
            print(f"Keeping sample '{sample.name}' in channel '{channel.name}', significance = {z} >= {min_signif}.")
      if len(to_remove) == 0 :
        continue
      if len(to_remove) == 1 and method == 'merge_together' :
        print(f"Warning: sample {to_remove[0]} is the only sample with significance < {min_signif} in channel '{channel.name}'. Since method {method} was selected, nothing to be done.")
        continue
      if len(to_keep) == 0 :
        print(f"All samples in channel '{channel.name}' to be pruned away, removing channel")
        self.model.channels.pop(channel.name)
        continue
      if method == 'prune' :
        for sample_name in to_remove : channel.samples.pop(sample_name)
      elif method == 'merge_together' or method == 'merge_existing' :
        if method == 'merge_existing' :
          existing = min(to_keep, key=to_keep.get)
          to_remove.insert(0, existing)
          merged_name = existing + '+merged'
          if self.verbosity > 0 :
            print(f"Merging {len(to_remove) - 1} sample(s) with significance < {min_signif} with sample '{existing}' in channel '{channel.name}'.")
        else :
          merged_name = to_remove[0] + '+merged'
          if self.verbosity > 0 :
            print(f"Merging {len(to_remove)} sample(s) with significance < {min_signif} into sample '{merged_name}' in channel '{channel.name}'.")
        self.model = SampleMerger(self.model, to_remove, merged_name, 1, [ channel.name ], 1, self.verbosity).merge()
      else :
        raise ValueError(f"Unknown pruning method '{method}' (should be 'merge_existing', 'merge_together' or 'prune')")
    if changed : self.model.set_internal_vars()
    return self.model


# -------------------------------------------------------------------------
class ParBound :
  """Class to define and enforce parameter bounds

  Defines upper and lower bounds on a model parameter,
  and implements a test method applied to :class:`Parameters`
  objects.

  Atttributes:
    par    (str)   : parameter name
    min_value (float) : parameter lower bound (`None` if no bound)
    max_value (float) : parameter upper bound (`None` if no bound)
  """

  def __init__(self, par : str, min_value : float = None, max_value : float = None) :
    """Initialize the object

    Defines a selection min_value <= par <= max_value.
    Both bounds are optional and can be omitted by passing `None` as
    the corresponding argument (also default).

    Args:
      par    : parameter name
      min_value : parameter lower bound (`None` for no bound, default)
      max_value : parameter upper bound (`None` for no bound, default)
    """
    self.par = par
    self.min_value = min_value
    self.max_value = max_value

  def bounds(self) :
    return (self.min_value, self.max_value)

  def is_fixed(self) :
    return self.min_value == self.max_value

  def is_free(self) :
    return self.min_value < self.max_value

  def __and__(self, other) :
    if self.par != other.par : return None
    new_min_value = self.min_value if other.min_value is None else other.min_value if self.min_value is None else max(self.min_value, other.min_value)
    new_max_value = self.max_value if other.max_value is None else other.max_value if self.max_value is None else min(self.max_value, other.max_value)
    return ParBound(self.par, new_min_value, new_max_value)

  def test_value(self, value) -> bool :
    return (value >= self.min_value if self.min_value is not None else True) and (value <= self.max_value if self.max_value is not None else True)

  def test(self, pars : Parameters) -> bool :
    """Applies the selection to a :class:`Parameters` object

    Args:
      pars : a set of model parameter
    Returns:
     `True` if the parameters pass the selection, `False` if they fail.
    """
    try :
      return self.test_value(pars[self.par])
    except KeyError :
      return True

  def __str__(self) -> str :
    """Provides a description string for the object

    Returns:
      a description string
    """
    if self.is_fixed() : return f'{self.par} fixed at {self.min_value:g}'
    if self.max_value is not None and self.min_value is None : return f'{self.par} <= {self.max_value:g}'
    if self.min_value is not None and self.max_value is None: return f'{self.par} >= {self.min_value:g}'
    return f'{self.min_value:g} <= {self.par} <= {self.max_value:g}'

  def __repr__(self) -> str:
    """Provides a description string for the object

    Needed in addition to :meth:`__str__` to print out correctly
    lists of :class:`ParBound` objects.

    Returns:
      a description string
    """
    return self.__str__()

def pretty_dict(dic : dict, separator : str = ' = ', prefix = '') :
  if len(dic) == 0 : return ''
  max_length = max([ len(elem) for elem in dic ])
  return '\n'.join([ prefix + ('%-' + str(max_length) + f's{separator}{dic[elem]}') % elem for elem in dic])
