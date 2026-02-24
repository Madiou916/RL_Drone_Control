function xNext = step_disturbed(sys, x, u, bias, opts)
%{
STEP_DISTURBED  Calculate next [p_x, p_z, phi] and add noise to it

y[k] = Cx[k] + Du[k] 

Applies nominal system step and then injects bounded Gaussian disturbances
into velocity and angular rate states.

Inputs:
  sys   - system dynamics
  x     - current state
  u     - control input
  bias  - disturbance bias vector
  opts  - environment options (DistStd, DistBiasStd, DistClip)

Output:
  xNext - next disturbed state
%}

    if any(opts.DistStd(:) ~= 0) || any(opts.DistBiasStd(:) ~= 0)
        w = bias + opts.DistStd(:).*randn(3,1);
        w = max(min(w, opts.DistClip(:)), -opts.DistClip(:));
    else
        w = zeros(3,1);
    end

    xNext = sys.A*x + sys.B*u;

    if numel(xNext) >= 6
        xNext(1) = xNext(1) + w(1);
        xNext(2) = xNext(2) + w(2);
        xNext(3) = xNext(3) + w(3);
    end
end