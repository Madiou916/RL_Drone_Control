function stats = evaluate_agent(sys, mpc, agent, nRefs, Tsteps)
    rng(1234);
    rets = zeros(nRefs,1);
    lens = zeros(nRefs,1);
    crashes = zeros(nRefs,1);

    umin = mpc.u_min(:);
    umax = mpc.u_max(:);
    uScale = max((umax - umin)/2, 1e-6);

    for i = 1:nRefs
        ref = sample_ref(agent.envOpts.refXRange, agent.envOpts.refZRange);
        x = agent.envOpts.x0(:);
        bias = sample_dist_bias(agent.envOpts.DistBiasStd(:), agent.envOpts.DistClip(:));
        nom = rollout_nominal_mpc(sys, mpc, agent.envOpts.x0(:), ref, Tsteps, umin, umax);
        epRet = 0;
        crashed = false;

        for t = 1:Tsteps
            % Get nominal u and x
            uNom = nom.U(:,t);
            xNomNext = nom.X(:,t+1);

            % Get u from agent
            if isfield(agent,'type') && strcmpi(agent.type,'td3bc')
                u = td3bc_predict(agent, x, ref);
            else
                u = sup_predict_numeric(agent, x, ref);
            end
            u = clamp(u(:), umin, umax);

            % Get next x, r and done_signal given the agent's u 
            xNext = step_disturbed(sys, x, u, bias, agent.envOpts);
            [r, done, didCrash] = mpcmatch_reward_and_done(xNomNext, xNext, u, uNom, uScale, agent.envOpts);
            epRet = epRet + r;

            x = xNext;
            if didCrash
                crashed = true;
            end
            if done
                break;
            end
        end
        rets(i) = epRet;
        lens(i) = t;
        crashes(i) = double(crashed);
    end

    stats = struct();
    stats.avgReturn = mean(rets);
    stats.crashRate = mean(crashes);
    stats.avgLen    = mean(lens);
end