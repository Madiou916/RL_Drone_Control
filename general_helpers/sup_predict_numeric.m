function u = sup_predict_numeric(agentStruct, x, ref2)
%{
SUP_PREDICT_NUMERIC  Evaluate supervised agent numerically.

Applies input normalization (mu, sg) and evaluates either:
  • fitnet neural network
  • ridge regression model

Inputs:
  agentStruct - supervised agent
  x           - state
  ref2        - reference

Output:
  u - action vector
%}
    feat = make_obs(x, ref2);

    % If values of NN were normalised, normalise new value as well
    if isfield(agentStruct,'mu') && isfield(agentStruct,'sg')
        mu = agentStruct.mu(:);
        sg = agentStruct.sg(:);
        sg(sg < 1e-8) = 1;
        feat = (feat - mu) ./ sg;
    end

    if isfield(agentStruct,'type') && strcmpi(agentStruct.type,'fitnet') && isfield(agentStruct,'net')
        u = agentStruct.net(feat);
    elseif isfield(agentStruct,'type') && strcmpi(agentStruct.type,'ridge') && isfield(agentStruct,'W')
        u = agentStruct.W * feat;
    else
        error('Unsupported supervised agent format');
    end
    u = double(u(:));
end