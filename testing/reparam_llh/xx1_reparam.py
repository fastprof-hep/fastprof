pois = [
  { 'name' : 'xx1', 'initial_value' : 0.5, 'min_value' : 0, 'max_value' : 20 },
  { 'name' : 'xs2', 'initial_value' : 1.0, 'min_value' : 0, 'max_value' : 20 }
]

def parameterization(xx1, xs2) :
  return { "xs1" : 2*xx1, "xs2" : xs2 }

def jacobian(xx1, xs2) :
  return [ [2,0], [0,1] ]

def hessian(xx1, xs2) :
  return [ [ [0,0], [0,0] ], [ [0,0], [0,0] ] ]
