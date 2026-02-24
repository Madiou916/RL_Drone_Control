function [r, done, didCrash] = mpcmatch_reward_and_done(xNomNext, xNext, u, uMpc, uScale, opts)
%{
MPCMATCH_REWARD_AND_DONE  Compute step reward and epidsode termination flag

Computes reward based on deviation from nominal (=optimal) MPC trajectory and action.
Checks for crashes based on state limits.

Inputs:
  xNomNext - next nominal MPC state
  xNext    - next actual state
  u        - agent action
  uMpc     - MPC action
  uScale   - action scaling vector
  opts     - environment options (scales, limits, weights)

Outputs:
  r        - reward in [0,1]
  done     - episode termination flag
  didCrash - crash indicator
%}
    % Calcualte x and u deviation from nominal (=optimal) situation
    dx = xNext(:) - xNomNext(:);
    du = u(:) - uMpc(:);

    s = [opts.PosScale; opts.PosScale; opts.PhiScale; opts.VelScale; opts.VelScale; opts.WScale];
    s(s < 1e-6) = 1;

    dxn = dx ./ s;
    dun = du ./ uScale(:);

    cost = opts.wStateToMPC * sum(dxn.^2) + opts.wActToMPC * sum(dun.^2);
    cost = min(cost, 50);
    r = exp(-opts.RewardAlpha * cost);
    r = max(min(r,1.0),0.0);

    % Determine done flag
    done = false;
    didCrash =  any(xNext <= opts.x_min | xNext >= opts.x_max);
    if didCrash
        r = 0.0;
        done = true;
    end
end