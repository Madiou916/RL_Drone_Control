function u = td3bc_predict(agent, x, ref)
%{
TD3BC_PREDICT  Computes control input using a TD3+BC policy

Forms an observation from the current state and reference, evaluates the
actor network, and returns the predicted control input. If bounds are
defined in the agent, the output is clipped accordingly.

Inputs:
  agent - TD3+BC agent with actorNet and optional u_min, u_max
  x     - current state vector
  ref   - reference vector

Outputs:
  u     - predicted control input (clipped if limits exist)
%}

    obs = make_obs(x, ref);
    dlObs = dlarray(single(obs), 'CB');
    dlU = forward(agent.actorNet, dlObs);
    u = double(extractdata(dlU(:)));

    if isfield(agent,'u_min') && isfield(agent,'u_max')
        u = min(max(u, agent.u_min(:)), agent.u_max(:));
    end
end
