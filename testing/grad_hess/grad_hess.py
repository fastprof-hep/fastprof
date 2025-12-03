from fastprof import Model, Data
model = Model.create('examples/high_stats_two_bins.json')
data = Data(model).load('examples/high_stats_two_bins.json')
print('@', str(model.gradient(model.ref_pars, data)).replace('\n', '\n@ '))
print('@', str(model.hessian(model.ref_pars, data)).replace('\n', '\n@ '))

