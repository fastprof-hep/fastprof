#! /usr/bin/env python

__doc__ = """
*Merge model samples*

"""
__author__ = "N. Berger <Nicolas.Berger@cern.ch"

import os, sys
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import matplotlib.pyplot as plt
import numpy as np
import json
import re

from fastprof import Model, Data, SampleMerger, ModelReparam
from fastprof_utils import make_model, make_data, process_pois, process_expressions


####################################################################################################################################
###

def make_parser() :
  parser = ArgumentParser("merge_channels.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"    , type=str  , required=True    , help="Name of markup file defining model")
  parser.add_argument("-d", "--data-file"     , type=str  , default=None     , help="Use the dataset stored in the specified markup file")
  parser.add_argument("-o", "--output-file"   , type=str  , required=True    , help="Name of output file")
  parser.add_argument("-s", "--samples"       , type=str  , required=True    , help="Samples to merge, as channel1:merged1=sample1+sample2...:norm1,... ")
  parser.add_argument("-e", "--expressions"   , type=str  , default=None     , help="New expressions to add (comma-separated list of the form name=type:data)")
  parser.add_argument("-p", "--pois"          , type=str  , default=None     , help="POI(s) to be added or modified (comma-separated list)")
  parser.add_argument("-c", "--channels"      , type=str  , default=None     , help="Channels in which to merge (comma-separated list), all channels by default")
  parser.add_argument("-n", "--norms"         , type=str  , default=None     , help="Normalizations of the samples, merged1=norm1~...")
  parser.add_argument(      "--nominal-norms" , type=str  , default=None     , help="Nominal norms as merged1:nominal1~")
  parser.add_argument("-v", "--verbosity"     , type=int  , default=0        , help="Verbosity level")
  return parser


def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args(argv)
  if not options :
    parser.print_help()
    sys.exit(0)

  model = make_model(options)
  data = make_data(model, options)
  reparam = ModelReparam(model, verbosity=options.verbosity)

  if options.pois is not None :
    add_pois = []
    pois = process_pois(options.pois, model, check_pois=False, set_pois = False)
    for poi in pois :
      if poi.name in model.pois :
        raise KeyError("POI {poi.name} already exists in model, cannot add.")
      else :
        add_pois.append(poi)
    if len(add_pois) > 0 :
      reparam.add_pois(add_pois)

  if options.expressions is not None :
    add_expressions = process_expressions(options.expressions, model)
    reparam.add_expressions(add_expressions)

  merges = []
  try:
    merge_specs = options.samples.replace(' ', '').replace('\n', '').split(',')
    for merge_spec in merge_specs :
      splits = merge_spec.split(':')
      channels = splits[0].split('|')
      if channels == [''] : channels = None
      merge_spec = splits[1]
      norm_name = splits[2]
      merge_splits = merge_spec.split('=')
      merged_name = merge_splits[0]
      sample_specs = merge_splits[1].split('+')
      merged_samples = []
      for channel in model.channels.values() :
        if channels is not None and channel.name not in channels : continue
        for sample in channel.samples :
          if any([ re.fullmatch(sample_spec, sample) for sample_spec in sample_specs ]) :
            merged_samples.append(sample)
      merges.append({ 'name' : merged_name, 'channels' : channels, 'norm' : norm_name, 'samples' : merged_samples })
  except Exception as inst :
    print(inst)
    raise ValueError('Could not parse merged sample specification, expected format channel:merged1=sampleA+sampleB:norm1~...')

  current_model = model
  for merge in merges :
    if options.verbosity > 0 :
      if merge['channels'] is None :
        print(f"In all channels, merging samples {merge['samples']} into new sample '{merge['name']}' with norm '{merge['norm']}'.")
      else :
        print(f"In channel(s) '{merge['channels']}', merging samples {merge['samples']} into new sample '{merge['name']}' with norm '{merge['norm']}'.")
    merger = SampleMerger(current_model, samples_to_merge=merge['samples'], merged_name=merge['name'],
                          merged_norm=merge['norm'], channels=merge['channels'], verbosity=options.verbosity)
    current_model = merger.merge()
    if current_model is None : return

  if data is not None :
    data.model = current_model
    data.save_with_model(options.output_file)
  else :
    current_model.save(options.output_file)


if __name__ == '__main__' : run()
