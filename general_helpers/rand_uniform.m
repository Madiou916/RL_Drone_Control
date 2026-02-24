function r = rand_uniform(a,b)
%{
RAND_UNIFORM  Sample uniformly between a and b

Helper function for sample_ref. Extension of built-in rand function in MATLAB. Built-in rand
function only samples between [0,1]

Inputs:
  a, b - bounds

Output:
  r - random scalar
%}

    r = a + (b-a)*rand(1,1);
end