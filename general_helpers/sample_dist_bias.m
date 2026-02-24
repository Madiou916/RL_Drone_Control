function b = sample_dist_bias(biasStd, clip)
%{
SAMPLE_DIST_BIAS  Create wind disturbances

For every output variable [p_x, p_z, phi], create a disturbance according to 
disturbance[i] = biasStd[i] * eps, where eps ~ Normal(0,1)
AND
-clip =< wind disturbance =< clip 

Inputs:
  biasStd - standard deviation vector
  clip    - clipping limits

Output:
  b - sampled bias vector
%}

    if isempty(biasStd) || all(biasStd(:) == 0)
        b = zeros(3,1);
        return;
    end
    b = biasStd(:).*randn(3,1);
    b = max(min(b, clip(:)), -clip(:));
end