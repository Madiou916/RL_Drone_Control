function ref = sample_ref(xRange, zRange)
%{
SAMPLE_REF  Sample a random reference position.

Inputs:
  xRange - [xmin, xmax]
  zRange - [zmin, zmax]

Output:
  ref - [x_ref; z_ref]
%}

    ref = [rand_uniform(xRange(1), xRange(2)); rand_uniform(zRange(1), zRange(2))];
end