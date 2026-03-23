#! /usr/bin/env python

__doc__ = """
*Tools to access ROOT workspaces, used by the convert_ws utility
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



class WSChannel :
  def __init__(self, name, index, pdf, obs, bins, selection) :
    self.name = name
    self.index = index
    self.pdf = pdf
    self.obs = obs
    self.bins = bins
    self.selection = selection
    self.samples = []
  def set_normpars(self, value : float = None) :
    for sample in self.samples :
      sample.set_normpar(value)
  def nbins(self) :
    return len(self.bins) - 1



class WSSample :
  def __init__(self, name, channel, normpar) :
    self.name = name
    self.channel = channel
    self.normpar = normpar
    self.nominal_norm = None
    self.nominal_yields = np.zeros(self.channel.nbins())
    self.yields = {}
    self.impacts = {}
  def set_normpar(self, value : float = None) :
    if self.normpar :
      self.normpar.setVal(self.nominal_norm if value is None else value)



class WSNuisancePar :
  def __init__(self, par, is_free) :
      self.name = par.GetName()
      self.unit = par.getUnit()
      self.obj = par
      self.is_free = is_free



class WSConstraint :
  def __init__(self, pdf, par, obs, width) :
    self.pdf = pdf
    self.par = par
    self.obs = obs
    self.width = width



class Integrator :

  def __init__(self, channel) :
    self.channel = channel

  def value(self) :
    pass

  def compute_yields(self) :
    yields = {}
    self.channel.set_normpars(0)
    yields['unassigned'] = self.value()
    for sample in self.channel.samples :
      if sample.normpar is None :
        yields[sample.name] = 0
      else :
        sample.set_normpar()
        yields[sample.name] = self.value() - yields['unassigned']
        sample.set_normpar(0)
    return yields


class PoissonIntegrator(Integrator) :

  def __init__(self, channel) :
    super().__init__(channel)
    if not isinstance(channel.pdf, ROOT.RooPoisson) :
      raise TypeError(f"ERROR: PoissonIntegrator can only use RooPoisson PDFs, got {channel.pdf.IsA().GetName()} instead,")


  def value(self) :
    return self.pdf.getMean().getVal()


class RangeIntegrator(Integrator) :

  def __init__(self, channel, range_name) :
    super().__init__(channel)
    self.range_name = range_name
    self.obs = self.channel.obs
    self.integral = self.channel.pdf.createIntegral(ROOT.RooArgSet(self.obs), ROOT.RooArgSet(self.obs), self.range_name)

  def value(self) :
    ROOT.RooMsgService.instance().setStreamStatus(1, False) # deactivate INFO messages
    result = self.channel.pdf.expectedEvents(0) * self.integral.getVal()
    ROOT.RooMsgService.instance().setStreamStatus(1, True) # reactivate INFO messages
    return result



class RooAddPdfIntegrator(Integrator) :

  def __init__(self, channel, range_name) :
    super().__init__(channel)
    if not isinstance(channel.pdf, ROOT.RooAddPdf) :
      raise TypeError(f"ERROR: PoissonIntegrator can only use  RooAddPdf PDFs, got {channel.pdf.IsA().GetName()} instead,")
    self.range_name = range_name
    obs = self.channel.obs
    pdf = self.channel.pdf
    self.terms = ROOT.RooArgList()
    # Keep track of the components as well, otherwise they get garbage-collected
    self.integrals = []
    self.products = []
    print(f'njpb loop over {pdf.pdfList().getSize()} components')
    for i in range(0, pdf.pdfList().getSize()) :
      norm_factor = pdf.coefList().at(i)
      integral = pdf.pdfList().at(i).createIntegral(ROOT.RooArgSet(obs), ROOT.RooArgSet(obs), range_name)
      product = ROOT.RooProduct(f'prod_term_{i}_{range_name}', '', ROOT.RooArgList(norm_factor, integral))
      self.terms.add(product)
      self.integrals.append(integral)
      self.products.append(product)
    self.integral = ROOT.RooAddition(f'fast_integral_{range_name}', '', self.terms)


  def value(self) :
    return self.integral.getVal()




####################################################################################################################################
###

class WSReader :

  def __init__(self, ws, model_config_name, data_only, verbosity = 0, validation_points = None) :
    self.ws = ws
    self.data_only = data_only
    self.verbosity = verbosity
    self.validation_points = validation_points

    self.mconfig = ws.obj(model_config_name)
    if not self.mconfig : raise KeyError(f"Model config '{model_config_name}' not found in workspace '{ws.GetName()}'.")

    self.mconfig_pdf  = self.mconfig.GetPdf()
    self.mconfig_pois = self.mconfig.GetParametersOfInterest().selectByAttrib('Constant', False)
    self.mconfig_nps  = self.mconfig.GetNuisanceParameters().selectByAttrib('Constant', False)
    self.mconfig_aux  = self.mconfig.GetGlobalObservables()
    self.mconfig_obs  = self.mconfig.GetObservables()

    self.constraints  = {}
    self.nps = []
    self.channels = []


  def process_workspace(self, data_name, asimov, sample_normpars, rebin_data : int = 0, selected_channels : list = [], bins : list = None,
                        default_sample = None, epsilon : float = 1) :
    # First some checks that we are OK
    if not self.pre_check() : return
    # Try to identify workspace components in order:
    # - constraints
    # - channels (each with its PDFs)
    # - NPs (needs constraints)
    # - dataset (needs channels)
    # - samples
    # - impacts
    self.channels = self.find_channels(selected_channels, bins)
    self.find_constraints()
    self.find_nps()
    if not self.data_only :
      for channel in self.channels :
        channel.samples = self.find_samples(channel, sample_normpars, default_sample)
      self.make_impacts(epsilon)
    self.dataset = self.make_data(data_name, asimov, rebin_data)


  def write_output(self, output_file, output_name = 'model', digits = None, packing_tolerance = None, markup = 'json') :
    # Write out the results
    sdict = {}
    self.pack_data(digits, packing_tolerance)
    self.fill_dict(sdict, output_name)
    with open(output_file, 'w') as fd:
      if markup == 'json' :
        json.dump(sdict, fd, ensure_ascii=True, indent=3)
      else :
        yaml.dump(sdict, fd, sort_keys=False, default_flow_style=None, width=10000)

    # If requested, dump validation output
    if self.validation_points is not None :
      valid_lists = {}
      for poi in pois : valid_lists[poi.GetName()] = poi.getVal()
      valid_lists['points'] = self.validation_points.tolist()
      for channel in self.channels :
        channel_valid = {}
        for par in self.nps :
          for i, sample in enumerate(channel.samples) :
            if np.count_nonzero(sample.nominal_yields) == 0 :
              channel.valid_data[par.name] = np.concatenate([channel.valid_data[par.name][:i], channel.valid_data[par.name][i+1:]])
          channel_valid[par.name] = channel.valid_data[par.name].tolist()
        valid_lists[channel.name] = channel_valid
      split_name = os.path.splitext(output_file)
      validation_filename = split_name[0] + '_validation' + split_name[1]
      with open(validation_filename, 'w') as fd:
       json.dump(valid_lists, fd, ensure_ascii=True, indent=3)


  # Redefine as necessary
  def pre_check(self) :
    for component in self.mconfig_pdf.getComponents() :
      if isinstance(component, ROOT.RooSimultaneous) : return True
    return False


  # Redefine as necessary
  def find_channels(self, selected_channels : list = None, binning : list = None) :
    # if 'selected_channels' is not None, only returns chanels in the list
    channels = []
    for component in self.mconfig_pdf.getComponents() :
      if isinstance(component, ROOT.RooSimultaneous) :
        cat = component.indexCat()
        for i in range(0, cat.size()) :
          catname = cat.lookupType(i).GetName()
          if selected_channels is not None and not str(i) in selected_channels and not catname in selected_channels : continue
          pdf = self.core_pdf(component.getPdf(catname))
          obs = self.pdf_obs(pdf)
          selection = f'{cat.GetName()}=={i}'
          channel = WSChannel(catname, i, pdf, obs, self.find_bins(obs, binning), selection)
          channels.append(channel)
        return channels
    return None


  # Redefine as necessary
  def create_integrator(self, channel, range_name = '') :
    if isinstance(channel.pdf, ROOT.RooPoisson) :
      return PoissonIntegrator(channel)
    elif isinstance(channel.pdf, ROOT.RooAddPdf) :
      return RooAddPdfIntegrator(channel, range_name)
    else :
      return RangeIntegrator(channel, range_name)


  def find_constraints(self) :
    for pdf in self.ws.allPdfs() :
      matching_auxs = pdf.getObservables(self.mconfig_aux)
      if len(matching_auxs) == 0 : continue
      if len(matching_auxs) > 1 :
        # comment out the line below since too many false positives (any higher-lelve PDFs including constraints, basically...)
        #print(f"WARNING: ignoring constraint '{pdf.GetName()}' found on multiple aux obs '{','.join([ par.GetName() for par in matching_auxs ])}'.")
        continue
      matching_pars = pdf.getObservables(self.mconfig_nps)
      if len(matching_pars) == 0 :
        print(f"WARNING: ignoring constraint '{pdf.GetName()}' which involves no NPs.")
        continue
      if len(matching_pars) > 1 :
        print(f"WARNING: ignoring constraint '{pdf.GetName()}' found on multiple NPs '{','.join([ par.GetName() for par in matching_pars ])}'.")
        continue
      maux = ROOT.RooArgList(matching_auxs).at(0)
      mpar = ROOT.RooArgList(matching_pars).at(0)
      width = 1
      if isinstance(pdf, ROOT.RooGaussian) :
        width = pdf.getSigma().getVal()
      elif isinstance(pdf, ROOT.RooPoisson) :
        width = math.sqrt(pdf.getMean().getVal())
      else:
        print(f"WARNING: unsupported type '{pdf.IsA().GetName()}' for constraint '{pdf.GetName()}', using a width of 1.")
      print(f"INFO: Matching aux '{maux.GetName()}' to NP '{mpar.GetName()}, constraint width = {width}'")
      self.constraints[mpar.GetName()] = WSConstraint(pdf, mpar, maux, width)
  

  def find_nps(self) :
    for par in self.mconfig_nps :
      print(f"Adding {'free' if par.GetName() not in self.constraints else 'constrained'} NP {par.GetName()}")
      self.nps.append(WSNuisancePar(par, par.GetName() not in self.constraints))


  def core_pdf(self, pdf) :
    if isinstance(pdf, ROOT.RooProdPdf) :
      for i in range(0, pdf.pdfList().getSize()) :
        core = pdf.pdfList().at(i)
        if len(core.getObservables(self.mconfig_aux)) > 0 : continue # skip constrain PDFs
        if isinstance(core, ROOT.RooAbsPdf) : return core
        print(f"WARNING: skipping unexpected component of class '{pdf.IsA().GetName()}' in PDF '{pdf.GetName()}'.")
      return None
    return pdf


  def pdf_obs(self, pdf) :
    obs = self.mconfig_obs.selectCommon(pdf.getVariables())
    if obs.getSize() == 0 :
      raise ValueError(f"ERROR: No observables found for PDF ''{pdf.GetName()}'.")
    if obs.getSize() > 1 :
      raise ValueError(f"ERROR: PDF '{pdf.GetName()}' with multuiple ({obs.getSize()}) observables not supported yet.")
    return ROOT.RooArgList(obs).at(0)


  def find_bins(self, obs, binning : list = None) :
    if binning is not None : return binning
    if obs is not None :
      binning = obs.getBinning()
      return [ binning[i] for i in range(0, binning.numBoundaries()) ]
    return None


  def find_samples(self, channel : WSChannel, sample_normpars, default_sample) :
    samples = []
    channel.default_sample = None # the sample to which unassigned variations will be associated (e.g. spurious signal, not scaled by any sample normpars)
    normpars = {}
    if '' in sample_normpars : # the '' entry applies to all channels, so use it for everyone
      normpars.update(sample_normpars[''])
    if channel.name in sample_normpars :
      normpars.update(sample_normpars[channel.name])
    for sample_name, normpar in normpars.items() :
      sample = WSSample(sample_name, channel, normpar)
      if re.match(default_sample, sample.name) : channel.default_sample = sample
      if self.verbosity > 1 :
        print(f"Creating sample '{sample.name}' in channel '{channel.name}' with normalization parameter '{sample.normpar.GetName()}'.")
      samples.append(sample)
    if channel.default_sample is None :
      default_sample = WSSample('unassigned_background', channel, None)
      samples.append(default_sample)
      channel.default_sample = default_sample
    return samples


  def make_data(self, data_name, asimov, rebin_data) :
    if data_name != '' :
      self.data = self.ws.data(data_name)
      if self.data is None :
        ds = [ d.GetName() for d in ws.allData() ]
        raise KeyError(f"Dataset 'data_name' not found in workspace. Available datasets are: {', '.join(ds)}.")
      # If we specified both, then it means an Asimov with NP values profiled on the observed
      if data_name != '' and asimov is not None :
        print('=== Generating the main dataset as an Asimov, fitted as below')
        self.data = make_asimov(asimov, self.data)
    elif asimov is not None :
      self.data = make_asimov(asimov)
    else :
      self.data = None
    if rebin_data and isinstance(self.data, ROOT.RooDataSet) :
      rebinnings = {}
      for channel in channels : rebinnings[channel.obs] = rebin_data
      self.unbinned_data = self.data
      self.data = make_binned(self.data, rebinnings)
    self.data_hists = {}
    if self.data :
      for channel in self.channels :
        bin_array = array.array('d', channel.bins)
        self.data_hists[channel.name] = ROOT.TH1D('%s_hist' % channel.name, 'Data histogram for channel %s' % channel.name, channel.nbins(), bin_array)
        selection = channel.selection if channel.selection is not None else ''
        self.data.fillHistogram(self.data_hists[channel.name], ROOT.RooArgList(channel.obs), selection)


  def make_impacts(self, epsilon : float) :
    self.prepare_normpars()
    self.prepare_nps()
    # Fill the channel information
    self.compute_impacts(epsilon)


  def prepare_normpars(self) :
    # Perform some checks on normpars and adjust if needed
    # 1. We need to be able to set normpars to 0, so we can get the yields for the other components, so make sure their range allows it.
    # 2. The current value of the normpar defines the nominal yields for that sample, so it should not be zero. If it is, set it to 2*variation.
    for channel in self.channels :
      for sample in channel.samples :
        if sample.normpar is None : continue
        if sample.normpar.getMin() > 0 : sample.normpar.setMin(0) # allow setting variable to 0
        if sample.normpar.getMax() < 0 : sample.normpar.setMax(0) # allow setting variable to 0
        if sample.normpar.getVal() == 0 :
          if sample.normpar.getError() > 0  :
            print(f"INFO : Normalization parameter {sample.normpar.GetName()} for sample {sample.name} of channel {channel.name} is 0, will use twice the uncertainty {sample.normpar.getError()} as nominal.")
            sample.normpar.setVal(2*sample.normpar.getError())
          else :
            raise ValueError(f"Parameter {sample.normpar.GetName()} has null value and error <= 0, cannot be used to normalize sample {sample.name} of channel {channel.name}. Please modify the workspace so that the parameter has a non-zero value that can be used to compute nominal yields for this sample.")
        print(f"INFO : Yields for sample {sample.name} of channel {channel.name} will use {sample.normpar.GetName()} = {sample.normpar.getVal()} as nominal.")
        sample.nominal_norm = sample.normpar.getVal()


  def prepare_nps(self) :
    for par in self.nps :
      par.nominal = par.obj.getVal()
      # For each NP, we need to set a variation that will be used to compute its impacts. This needs to be "sensible"
      # in the sense that if it's too large or too small, the computed impacts may nt be representative. This is an issue for too-large values in particular,
      # since the impacts may then be so large they violate the lineaity conditions in the SLLS.
      # - For free parameters (without a Gaussian aux measurement), we can take the error as the variation, since this is by definition the expected range of variation
      # - For constrained parameter, one has both the width of the constraint to the uncertainty. In general both may match, but the uncertainty should be more
      #   suitable for overconstrained parameters (where the data dominates so error << constraint width). So use this, or constraint width as fallback.
      par.variation = par.obj.getError()
      if par.variation <= 0 :
        par.variation = 1 if par.is_free else self.constraints[par.name].width
        print(f'Warning: parameter {par.name} has an uncertainty {par.obj.getError()} <= 0, using {par.variation} as variation instead.')
      print(f'=== Parameter {par.name} : using variation {par.variation} from nominal value {par.nominal} for impact computation')


  def compute_impacts(self, epsilon : float) :
    for channel in self.channels :
      if self.verbosity > 0 : print(f"=== Processing channel {channel.name} ({channel.index} of {len(self.channels)})")
      if self.validation_points is not None :
        channel.valid_data = {}
        for par in self.nps :
          channel.valid_data[par.name] = np.ndarray((len(channel.samples), channel.nbins(), len(validation_points)))
      channel.set_normpars(0)
      for sample in channel.samples :
        for par in self.nps :
          sample.impacts[par.name] = []
      if self.verbosity > 0 :
        print('=== Nominal NP values (%d):' % len(self.nps))
        for par in self.nps : par.obj.Print()
      for k in range(0, channel.nbins()) :
        if channel.nbins() > 1 :
          print(f"=== Bin [{channel.bins[k]}, {channel.bins[k+1]}] ({k} of {channel.nbins()})")
          range_name = f"bin_{k}"
          ROOT.RooMsgService.instance().setStreamStatus(1, False) # deactivate INFO messages
          channel.obs.setRange(range_name, channel.bins[k], channel.bins[k + 1])
          ROOT.RooMsgService.instance().setStreamStatus(1, True) # reactivate INFO messages
        else :
          print(f"=== Bin {channel.bins[k]} (1 of 1)")
          range_name = ''
        integrator = self.create_integrator(channel, range_name)
        if len(self.nps) == 0 :
          sys.stderr.write("\rProcessing bin %d of %d in channel '%s' (%d of %d)" % (k+1, channel.nbins(), channel.name, channel.index + 1, len(self.channels)))
        if self.verbosity > 2 :
          print('Normpar values:')
          for sample in channel.samples :
            if sample.normpar is not None : print(sample.normpar.GetName(), '=', sample.normpar.getVal())
        nominal_yields = integrator.compute_yields()
        for sample in channel.samples :
          sample.nominal_yields[k] = nominal_yields[sample.name]
          if sample.normpar is not None :
            if self.verbosity > 0 : print(f"-- Nominal {sample.name} = {sample.nominal_yields[k]} ({sample.normpar.GetName()} = {sample.nominal_norm})")
          else :
            if self.verbosity > 0 : print(f"-- Nominal {sample.name} = {sample.nominal_yields[k]}")
        for p, par in enumerate(self.nps) :
          sys.stderr.write(f"\rProcessing channel '{channel.name}' ({channel.index + 1} of {len(self.channels)}), bin {k+1:3d} of {channel.nbins():3d}, NP {p+1:4d} of {len(self.nps):4d} [{par.name[:30]:30s}]")
          sys.stderr.flush()
          delta = par.variation * epsilon
          impacts = {}
          for sample in channel.samples : impacts[sample.name] = {}
          for variation in [ -1.0, 1.0 ] :
            channel.set_normpars()
            par.obj.setVal(par.nominal + variation*delta)
            mod_yields = integrator.compute_yields()
            par.obj.setVal(par.nominal)
            for sample in channel.samples :
              impacts[sample.name][variation] = (mod_yields[sample.name]/nominal_yields[sample.name])**(1/epsilon) - 1 if nominal_yields[sample.name] != 0 else 0
              if self.verbosity > 2 :
                print(f"'-- sample {sample.name}, parameter {par.name:>10s} ({par.nominal:g} {variation:+g} * {delta:g}) impact = {impacts[sample.name][variation]} (mod {mod_yields[sample.name]} vs. ref {nominal_yields[sample.name]})")
              elif self.verbosity > 1 :
                print(f"'-- sample {sample.name}, parameter {par.name:>10s} : {variation:+g} sigma impact = {impacts[sample.name][variation]}")
          for sample in channel.samples :
            sample.impacts[par.name].append(sum([ i/v for v, i in impacts[sample.name].items()])/len(impacts[sample.name]))
          if self.validation_points is not None :
            par_data = channel.valid_data[par.name]
            for v, val in enumerate(self.validation_points) :
              channel.set_normpars()
              par.obj.setVal(par.nominal + val*par.variation)
              valid_yields = integral.compute_yields()
              par.obj.setVal(par.nominal)
              for s, sample in enumerate(channel.samples) :
                par_data[s,k,v] = valid_yields[sample.name]/max(nominal_yields[sample.name], 1E-5)
                print(f"== validation {par.name:-10s}: {val:+6g} variation = {str(par_data[s,i,k])}")
      channel.set_normpars()
      sys.stderr.write('\n')


  def pack_data(self, digits, packing_tolerance) :
    if digits is not None :
      for channel in self.channels :
        for sample in channel.samples :
          sample.nominal_yields = Serializable.trim_list(sample.nominal_yields, digits)
        if not self.validation_points : continue
        for par in self.nps :
          for v, val in enumerate(self.validation_points) :
            for s, sample in enumerate(channel.samples) :
              channel.valid_data[par.name][s,:,v] = Serializable.trim_list(channel.valid_data[par.name][s,:,v], digits)
    if packing_tolerance is not None :
      for channel in self.channels :
        for sample in channel.samples :
          new_impacts = {}
          for par_name in sample.impacts :
            impact = Serializable.pack(sample.impacts[par_name], packing_tolerance, digits)
            if impact is not None : new_impacts[par_name] = impact
          sample.impacts = new_impacts


  def fill_dict(self, sdict, output_name : str = '') :
    if not self.data_only :
      model_dict = {}
      model_dict['name'] = output_name
      # POIs
      poi_specs = []
      for poi in self.mconfig_pois :
        poi_spec = {}
        poi_spec['name'] = poi.GetName()
        poi_spec['unit'] = poi.getUnit()
        poi_spec['min_value'] = poi.getMin()
        poi_spec['max_value'] = poi.getMax()
        poi_spec['initial_value'] = poi.getVal()
        poi_specs.append(poi_spec)
      model_dict['POIs'] = poi_specs
      # NPs
      np_specs = []
      for par in self.nps :
        np_spec = {}
        np_spec['name'] = par.name
        np_spec['unit'] = par.unit
        np_spec['nominal_value'] = par.nominal
        np_spec['variation'] = par.variation
        np_spec['constraint'] = None if par.is_free else self.constraints[par.name].width
        np_spec['aux_obs'] = None if par.is_free else self.constraints[par.name].obs.GetName()
        np_specs.append(np_spec)
      model_dict['NPs'] = np_specs
      # Aux obs
      aux_specs = []
      for par in self.constraints :
        aux_spec = {}
        aux = self.constraints[par].obs
        aux_spec['name']  = aux.GetName()
        aux_spec['unit']  = aux.getUnit()
        aux_spec['min_value'] = aux.getMin()
        aux_spec['max_value'] = aux.getMax()
        aux_specs.append(aux_spec)
      model_dict['aux_obs'] = aux_specs
      # Channels
      channel_specs = []
      for channel in self.channels :
        channel_spec = {}
        channel_spec['name'] = channel.name
        if len(channel.bins) > 2 :
          channel_spec['type'] = 'binned_range'
          bin_specs = []
          for b in range(0, channel.nbins()) :
            bin_spec = {}
            bin_spec['lo_edge'] = float(channel.bins[b])
            bin_spec['hi_edge'] = float(channel.bins[b+1])
            bin_specs.append(bin_spec)
          channel_spec['obs_name'] = channel.obs.GetTitle().replace('#','\\')
          channel_spec['obs_unit'] = channel.obs.getUnit()
          channel_spec['bins'] = bin_specs
        else :
          channel_spec['type'] = 'bin'
        sample_specs = []
        for sample in channel.samples :
          if np.count_nonzero(sample.nominal_yields) == 0 : continue
          sample_spec = {}
          sample_spec['name'] = sample.name
          if sample.normpar is not None :
            sample_spec['norm'] = sample.normpar.GetName()
            sample_spec['nominal_norm'] = sample.nominal_norm
          sample_spec['nominal_yields'] = sample.nominal_yields.tolist()
          sample_spec['impacts'] = sample.impacts
          sample_specs.append(sample_spec)
        channel_spec['samples'] = sample_specs
        channel_specs.append(channel_spec)
      model_dict['channels'] = channel_specs
      sdict['model'] = model_dict
    if self.data :
      data_dict = {}
      channel_data = []
      for channel in self.channels :
        channel_datum = {}
        channel_datum['name'] = channel.name
        if len(channel.bins) > 2 :
          channel_datum['obs_name'] = channel.obs.GetTitle().replace('#','\\')
          channel_datum['obs_unit'] = channel.obs.getUnit()
          bin_specs = []
          for b in range(0, channel.nbins()) :
            bin_spec = {}
            bin_spec['lo_edge'] = float(channel.bins[b])
            bin_spec['hi_edge'] = float(channel.bins[b+1])
            bin_spec['counts'] = self.data_hists[channel.name].GetBinContent(b+1)
            bin_specs.append(bin_spec)
          channel_datum['bins'] = bin_specs
        else :
          channel_datum['counts'] = self.data.get(channel.index).getRealValue(channel.obs.GetName())
        channel_data.append(channel_datum)
      data_dict['channels'] = channel_data
      # Aux obs
      aux_specs = []
      for par in self.constraints :
        aux_spec = {}
        aux = self.constraints[par].obs
        aux_spec['name']  = aux.GetName()
        aux_spec['value'] = aux.getVal()
        aux_specs.append(aux_spec)
      data_dict['aux_obs'] = aux_specs
      sdict['data'] = data_dict
    return sdict
