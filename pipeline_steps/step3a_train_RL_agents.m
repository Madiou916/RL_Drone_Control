function [agentNom, agentDist] = step3a_train_RL_agents(sys, mpc, supAgent, x0, create_new_buffer)
%{
TRAIN_RL_AGENTS  Train two TD3+BC reinforcement learning agents

Wrapper function for the training process. Defines training variables and environments and calls
train_td3bc_mpcmatch, which performs the actual TD3+BC algorithm

Two training environments are defined in train_RL_agents:
- an agent in a nominal environment (no wind disturbances)
- an agent in a wind disturbed environment

In both cases, the agents are trained using the IL (imitation learning) trained agents as a 
starting point. For each training environment, the agents are improved nTD3_BC_training_episodes
times using the TD3+BC algorithm.

Inputs:
  sys      - state space model for the 2D drone
  mpc      - MPC controller 
  supAgent - agent trained using imitation learning
  envCfg   - environment variabels

Outputs:
  agentNom  - best nominal agent
  agentDist - best disturbed agent
%}

sharedEnvOpts = struct();

% Starting point (fixed)
sharedEnvOpts.x0 = x0(:);
sharedEnvOpts.create_new_buffer = create_new_buffer;
sharedEnvOpts.x_min = mpc.x_min;
sharedEnvOpts.x_max = mpc.x_max;

% End point/ goal point/ reference point (varied)
sharedEnvOpts.seed = 999;
sharedEnvOpts.refXRange = [mpc.x_min(1); mpc.x_max(1)];
sharedEnvOpts.refZRange = [mpc.x_min(2); mpc.x_max(2)];
sharedEnvOpts = computeStateScalesFromMPCbounds(mpc, sharedEnvOpts);

% Weights in reward function
sharedEnvOpts.wStateToMPC = 1.0; % penalty on difference to state of MPC
sharedEnvOpts.wActToMPC   = 0.05; % penalty on difference of input u 
sharedEnvOpts.RewardAlpha = 1.0; % multiplier total cost

trainNom = struct();
trainNom.nTD3_BC_training_episodes = 5; % Number of loops in main training loop
trainNom.MaxStepsPerEpisode = 100; % Used in rollout_nominal_mpc
trainNom.BatchSize = 256;
trainNom.ReplayBufferLength = 2e3;
trainNom.WarmupSteps = 30; % 
trainNom.ActorLearnRate  = 1e-5; % like alpha in backpropagation
trainNom.CriticLearnRate = 1e-4; % like alpha in backpropagation
trainNom.ExplorationStd  = [0.001; 0.0003]; % more noise --> more exploration but potentially instability (for actions)
trainNom.TargetNoiseStd  = [0.01; 0.003]; % reduces Q function overerstimation
trainNom.TargetNoiseClip = [0.03; 0.01]; % prevents actions of leaving reasonable neighborhood
trainNom.Gamma = 0.99; % Discount parameter for future rewards in target value in MSBE (mean squared Bellman error)
trainNom.BcLambda = 0.5; % behavioural cloning parameter
trainNom.PolicyDelay = 2; % delay for updating target networks
trainNom.Rho   = 5e-3; % rho for polyak averaging

% Nominal environment parameters
envNom = sharedEnvOpts;
envNom.DistStd     = [0; 0; 0];
envNom.DistBiasStd = [0; 0; 0];
envNom.DistClip    = [0; 0; 0];

fprintf('\nStart training agent in non disturbed environment \n');
agentNom = train_td3bc_mpcmatch(sys, mpc, supAgent, trainNom, envNom);
fprintf('\nEnd training agent in non disturbed environment \n');

% Training of agent in disturbed environment
trainDist = trainNom;
trainDist.WarmupSteps = 5000;

envDist = sharedEnvOpts;
envDist.seed = 2027; % different seed then for nominal training

% Disturbances used for training
envDist.DistStd     = [0.06; 0.06; 0.00];
envDist.DistBiasStd = [0.10; 0.10; 0.00];
envDist.DistClip    = [0.30; 0.30; 0.00];

fprintf('\nStart training of DISTURBED agent \n');
agentDist = train_td3bc_mpcmatch(sys, mpc, supAgent, trainDist, envDist);
fprintf('\nFinished training of DISTURBED agent \n');

end

%% TD3+BC algorithm
function RLagent = train_td3bc_mpcmatch(sys, mpc, supAgent, trainOpts, envOpts)
%{
TRAIN_TD3BC_MPCMATCH  Train a TD3+BC agent to imitate MPC behavior.

Runs the full TD3+BC training loop according to the according algorithm

Inputs:
  sys       - 2D Drone state space model 
  mpc       - MPC controller
  supAgent  - agent trained using imitation learning
  trainOpts - training hyperparameters (either trainNom or trainDist)
  envOpts   - environment configuration (disturbances, limits, scaling)

Output:
  bundle - struct containing:
             agentInit, agentTrained, agentBest, stats
%}
    rng(envOpts.seed); % rng = random number generator

    obsDim = sys.nx;
    actDim = sys.nu;

    umin = mpc.u_min(:);
    umax = mpc.u_max(:);
    uScale = max((umax - umin)/2, 1e-6);
      
    % Initialize the actor and critic networks
    actorInitNet = build_actor_dlnet_from_supervised(supAgent, obsDim, actDim);
    actorNet = actorInitNet;
    actorTgt = actorNet;

    critic1Net = build_critic_dlnet(obsDim + actDim, 256);
    critic2Net = build_critic_dlnet(obsDim + actDim, 256);
    critic1Tgt = critic1Net;
    critic2Tgt = critic2Net;

    % Create the RL agent
    agentInit = struct('type','td3bc', 'actorNet',actorInitNet, 'u_min',umin, 'u_max',umax, ...
        'trainOpts', trainOpts, 'envOpts', envOpts);

    % Sanity check on cloning of IL network into RL agent
    xTest = zeros(sys.nx,1);
    refTest = [1.0; 2.0];
    uSup = sup_predict_numeric(supAgent, xTest, refTest);
    uSup = clamp(uSup(:), umin, umax);
    uInit = td3bc_predict(agentInit, xTest, refTest);
    uInit = clamp(uInit(:), umin, umax);
    fprintf('TD3+BC init clone mean abs diff (clamped) = %.8f\n', mean(abs(uSup(:)-uInit(:))));

    % Fill replay buffer with MPC rollouts
    if envOpts.create_new_buffer
        fprintf('Creating new buffer\n')
        buf = replay_buffer(trainOpts.ReplayBufferLength, obsDim, actDim);
        nEpisodes = 20;
        episodesDurations = zeros(nEpisodes,1); % Stores how long every episode takes

        for ep = 1:nEpisodes
            t_start = tic(); % Starting time of episode
            ref = sample_ref(envOpts.refXRange, envOpts.refZRange);
            x = envOpts.x0(:);
            bias = sample_dist_bias(envOpts.DistBiasStd(:), envOpts.DistClip(:));
            nom = rollout_nominal_mpc(sys, mpc, envOpts.x0(:), ref, trainOpts.MaxStepsPerEpisode, umin, umax);
            for t = 1:trainOpts.MaxStepsPerEpisode
                obs = make_obs(x, ref);
                [uExp, ~] = mpc.step(x, ref);
                uExp = clamp(uExp(:), umin, umax);
        
                uNom = nom.U(:,t);
                xNomNext = nom.X(:,t+1);
                xNext = step_disturbed(sys, x, uExp, bias, envOpts);
        
                [r, done] = mpcmatch_reward_and_done(xNomNext, xNext, uExp, uNom, uScale, envOpts);
                buf = buf_push(buf, obs, uExp, r, make_obs(xNext, ref), done, uExp);
                x = xNext;
                if done, break; end
            end
            
            episodesDurations(ep,1) = toc(t_start);
            fprintf('Buffer: Episode %d/%d completed | Duration: %.2f sec\n', ...
                ep, nEpisodes, episodesDurations(ep,1)); 
        end

        save('data/buffer.mat', 'buf')
    else
        fprintf('Loading existing buffer\n')
        load('data/buffer.mat', 'buf');
    end

    actorAvg = []; actorAvgSq = [];
    c1Avg = []; c1AvgSq = [];
    c2Avg = []; c2AvgSq = [];
    actorIter = 0; criticIter = 0;

    totalSteps = 0;
    episodeReturns = zeros(trainOpts.nTD3_BC_training_episodes,1);
    episodeLengths = zeros(trainOpts.nTD3_BC_training_episodes,1);
    crashes = zeros(trainOpts.nTD3_BC_training_episodes,1);

    % Main training loop
    disp('Starting main training loop')
    for ep = 1:trainOpts.nTD3_BC_training_episodes
        ref = sample_ref(envOpts.refXRange, envOpts.refZRange);
        x = envOpts.x0(:);
        bias = sample_dist_bias(envOpts.DistBiasStd(:), envOpts.DistClip(:));
        nom = rollout_nominal_mpc(sys, mpc, envOpts.x0(:), ref, trainOpts.MaxStepsPerEpisode, umin, umax);
        epRet = 0;
        crashed = false;

        for t = 1:trainOpts.MaxStepsPerEpisode
            totalSteps = totalSteps + 1;
            obs = make_obs(x, ref);

            % Calculate nominal (= optimal) path
            try
                [uExp, ~] = mpc.step(x, ref);
            catch ME
                crashed = true;
                epRet = 0;
                break
            end

            uExp = clamp(uExp(:), umin, umax);
            uNom = nom.U(:,t);
            xNomNext = nom.X(:,t+1);

            % Calculate (s,a,r,s',d, exp) values
            u = actor_predict_from_net(actorNet, obs);
            u = clamp(u(:), umin, umax);
            u = u + trainOpts.ExplorationStd(:) .* randn(actDim,1);
            u = clamp(u(:), umin, umax);

            xNext = step_disturbed(sys, x, u, bias, envOpts);
            xNext = min(max(xNext, envOpts.x_min), envOpts.x_max);

            [r, done, didCrash] = mpcmatch_reward_and_done(xNomNext, xNext, u, uNom, uScale, envOpts);
            crashed = crashed || didCrash;
            epRet = epRet + r;

            % Push (s,a,r,s',d, exp) into the buffer
            buf = buf_push(buf, obs, u, r, make_obs(xNext, ref), done, uExp);

            x = xNext;

            % Start updating the networks if buffer is sufficiently filled
            if buf.count >= trainOpts.BatchSize
                % Generate sample from the buffer
                [bObs, bAct, bR, bNextObs, bDone, bExp] = buf_sample(buf, trainOpts.BatchSize);

                % Update Q network
                criticIter = criticIter + 1;
                [critic1Net, c1Avg, c1AvgSq, critic2Net, c2Avg, c2AvgSq] = ...
                    td3_update_critics(critic1Net, critic2Net, critic1Tgt, critic2Tgt, actorTgt, ...
                                      bObs, bAct, bR, bNextObs, bDone, ...
                                      trainOpts, umin, umax, criticIter, ...
                                      c1Avg, c1AvgSq, c2Avg, c2AvgSq);

                % Delayed update of target networks 
                if totalSteps > trainOpts.WarmupSteps && mod(criticIter, trainOpts.PolicyDelay) == 0
                    actorIter = actorIter + 1;
                    [actorNet, actorAvg, actorAvgSq] = td3bc_update_actor(actorNet, critic1Net, ...
                        bObs, bExp, trainOpts, umin, umax, actorIter, actorAvg, actorAvgSq);

                    actorTgt   = soft_update(actorTgt, actorNet, trainOpts.Rho);
                    critic1Tgt = soft_update(critic1Tgt, critic1Net, trainOpts.Rho);
                    critic2Tgt = soft_update(critic2Tgt, critic2Net, trainOpts.Rho);
                end
            end

            if done
                break;
            end
        end

        episodeReturns(ep) = epRet;
        episodeLengths(ep) = t;
        if crashed
            crashes(ep,1) = 1;
        end

        % Give status update after every training round
        avgR = sum(episodeReturns(1:ep))/ep;
        avgLen = sum(episodeLengths(1:ep))/ep;
        avgCrash = sum(crashes(1:ep)) /ep;
        fprintf('Episode %3d/%3d | Return %.3f | AvgReturn %.3f | AvgLen %.1f | CrashRate %.2f\n', ...
            ep, trainOpts.nTD3_BC_training_episodes, epRet, avgR, avgLen, avgCrash);
    end

    RLagent = agentInit;
end

%% Simulation helper functions

%% Functions for updating networks
function [c1, c1Avg, c1AvgSq, c2, c2Avg, c2AvgSq] = td3_update_critics(c1, c2, c1T, c2T, aT, ...
    obs, act, r, nextObs, done, opts, umin, umax, iter, c1Avg, c1AvgSq, c2Avg, c2AvgSq)
%{
TD3_UPDATE_CRITICS  Perform TD3 critic update step.

Computes target Q-values using target networks, applies clipped target noise,
and updates both critics using Adam.

Inputs:
  c1, c2      - critic networks
  c1T, c2T    - target critic networks
  aT          - target actor network
  obs, act    - batch of observations and actions
  r           - rewards
  nextObs     - next observations
  done        - terminal flags
  opts        - training options
  umin, umax  - action bounds
  iter        - iteration counter
  c1Avg,...   - Adam optimizer states

Outputs:
  updated critic networks and optimizer states
%}
    % Determine next action (including 
    nextAct = actor_predict_batch(aT, nextObs);
    ns = opts.TargetNoiseStd(:);
    nc = opts.TargetNoiseClip(:);
    noise = ns .* randn(size(nextAct));
    noise = max(min(noise, nc), -nc);
    nextAct = nextAct + noise;
    nextAct = clamp(nextAct, umin, umax);

    % Calculate Q value of next state action pair using the target networks
    q1T = critic_predict_batch(c1T, nextObs, nextAct);
    q2T = critic_predict_batch(c2T, nextObs, nextAct);
    qT  = min(q1T, q2T);

    % Q target values
    y = r + opts.Gamma .* (1 - done) .* qT;
    y = dlarray(single(y), 'CB');

    % Update Q target networks
    [~, grad1] = dlfeval(@critic_gradients, c1, obs, act, y);
    [c1, c1Avg, c1AvgSq] = adamupdate(c1, grad1, c1Avg, c1AvgSq, iter, opts.CriticLearnRate);

    [~, grad2] = dlfeval(@critic_gradients, c2, obs, act, y);
    [c2, c2Avg, c2AvgSq] = adamupdate(c2, grad2, c2Avg, c2AvgSq, iter, opts.CriticLearnRate);
end

function [actor, aAvg, aAvgSq] = td3bc_update_actor(actor, critic1, obs, expAct, opts, umin, umax, iter, aAvg, aAvgSq)
%{
TD3BC_UPDATE_ACTOR  Update actor network based on TD3+BC

Computes gradient of:
    loss = -Q(s, π(s)) + λ * ||π(s) - expertAction||²
and updates actor using Adam.

Inputs:
  actor     - actor network
  critic1   - critic network
  obs       - batch of observations
  expAct    - expert actions (from MPC)
  opts      - training options (BcLambda, ActorLearnRate)
  umin, umax- action bounds
  iter      - iteration counter
  aAvg,...  - Adam optimizer states

Output:
  updated actor network and optimizer states
%}

    [~, gradA] = dlfeval(@actor_gradients_td3bc, actor, critic1, obs, expAct, opts, umin, umax);
    [actor, aAvg, aAvgSq] = adamupdate(actor, gradA, aAvg, aAvgSq, iter, opts.ActorLearnRate);
end

function [loss, grads] = critic_gradients(critic, obs, act, targetQ)
%{
CRITIC_GRADIENTS  Compute critic loss and gradients.

Helper function for td3_update_critics. Calculates the gradients for the ADAM optimizer, which 
updates the critic target networks. It also caltulcate the Mean Squared Bellman Error (MSBE):

MSBE = Loss = MSE(Q(s,a), targetQ)

Inputs:
  critic   - critic network
  obs      - observations
  act      - actions
  targetQ  - target Q-values

Outputs:
  loss     - Mean Squared Bellman Error
  grads    - gradients w.r.t. critic parameters
%}

    dlIn = dlarray(single([obs; act]), 'CB');
    q = forward(critic, dlIn);
    loss = mean((q - targetQ).^2, 'all');
    grads = dlgradient(loss, critic.Learnables);
end

function [loss, grads] = actor_gradients_td3bc(actor, critic1, obs, expAct, opts, umin, umax)
%{
ACTOR_GRADIENTS_TD3BC  Compute actor loss and gradients for TD3+BC.

Computes the TD3+BC actor loss, combining:
  - a reinforcement term:  -Q(s, π(s))
  - a behavioral cloning term:  ||π(s) − u_mpc||²

The final loss is:  loss = RL_loss + λ * BC_loss

Inputs:
  actor     - actor network
  critic1   - critic network for evaluating Q(s, π(s))
  obs       - batch of observations
  expAct    - expert (MPC) actions
  opts      - training options (includes BcLambda)
  umin, umax- action bounds

Outputs:
  loss      - TD3+BC actor loss
  grads     - gradients w.r.t. actor parameters
%}
    dlObs = dlarray(single(obs), 'CB');
    a = forward(actor, dlObs);
    a = clamp_dl(a, umin, umax);

    % Get Q value and 
    dlIn = cat(1, dlObs, a);
    q = forward(critic1, dlIn);
    rlLoss = -mean(q, 'all');

    dlExp = dlarray(single(expAct), 'CB');
    bcLoss = mean(sum((a - dlExp).^2, 1), 'all');

    loss = rlLoss + opts.BcLambda * bcLoss; % -Q(s, π(s)) + ||π(s) − u_mpc||²
    grads = dlgradient(loss, actor.Learnables);
end

function y = critic_predict_batch(critic, obs, act)
%{
CRITIC_PREDICT_BATCH  Evaluate critic network on a batch of observations

Inputs:
  critic - critic network
  obs    - observations
  act    - actions

Output:
  y - Q-values as double array
%}

    dlIn = dlarray(single([obs; act]), 'CB');
    q = forward(critic, dlIn);
    y = double(extractdata(q));
end

function a = actor_predict_batch(actor, obs)
%{
ACTOR_PREDICT_BATCH  Evaluate actor network on a batch of observations.

Inputs:
  actor - actor network
  obs   - observations

Output:
  a - actions as double array
%}

    dlObs = dlarray(single(obs), 'CB');
    a = forward(actor, dlObs);
    a = double(extractdata(a));
end

function u = actor_predict_from_net(actor, obs)
% TODO: create function description
    dlObs = dlarray(single(obs), 'CB');
    u = forward(actor, dlObs);
    u = double(extractdata(u));
end

function netT = soft_update(netT, netS, rho)
%{
SOFT_UPDATE  Polyak-averaged update of target network

Performs:
    theta_target <-- (1 - rho) theta_target + rho θ_source

Handles multiple network formats (dlnetwork, older DAG networks).

Inputs:
  netT - target network
  netS - source network
  rho  - update rate

Output:
  netT - updated target network
%}

    try
        netT = dlupdate(@(t,s) (1-rho).*t + rho.*s, netT, netS);
        return;
    catch

    end

    if exist('setLearnableParameterValue','file') == 2
        LT = netT.Learnables;
        LS = netS.Learnables;
        n = height(LT);
        for i = 1:n
            vT = LT.Value{i};
            vS = LS.Value{i};
            vNew = (1-rho).*vT + rho.*vS;
            netT = setLearnableParameterValue(netT, LT.Layer{i}, LT.Parameter{i}, vNew);
        end
        return;
    end


    try
        LT = netT.Learnables;
        LS = netS.Learnables;
        n = height(LT);
        for i = 1:n
            LT.Value{i} = (1-rho).*LT.Value{i} + rho.*LS.Value{i};
        end
        netT.Learnables = LT;
        return;
    catch

    end


    netT = netS;
end

%% Buffer helper functions
function buf = replay_buffer(capacity, obsDim, actDim)
%{
REPLAY_BUFFER  Create a replay buffer structure.

Inputs:
  capacity - max number of transitions
  obsDim   - observation dimension
  actDim   - action dimension

Output:
  buf - struct with storage arrays and counters
%}

    buf.capacity = capacity;
    buf.obs      = zeros(obsDim, capacity);
    buf.act      = zeros(actDim, capacity);
    buf.r        = zeros(1, capacity);
    buf.nextObs  = zeros(obsDim, capacity);
    buf.done     = zeros(1, capacity);
    buf.expAct   = zeros(actDim, capacity);
    buf.count = 0;
    buf.ptr = 1;
end

function buf = buf_push(buf, obs, act, r, nextObs, done, expAct)
%{
BUF_PUSH  Insert a transition into the replay buffer.

Inputs:
  buf      - replay buffer
  obs      - observation
  act      - action
  r        - reward
  nextObs  - next observation
  done     - terminal flag
  expAct   - expert action

Output:
  buf - updated buffer
%}

    i = buf.ptr;
    buf.obs(:,i) = obs(:);
    buf.act(:,i) = act(:);
    buf.r(:,i)   = r;
    buf.nextObs(:,i) = nextObs(:);
    buf.done(:,i) = double(done);
    buf.expAct(:,i) = expAct(:);
    buf.ptr = i + 1;
    if buf.ptr > buf.capacity, buf.ptr = 1; end
    buf.count = min(buf.count + 1, buf.capacity);
end

function [obs, act, r, nextObs, done, expAct] = buf_sample(buf, batchSize)
%{
BUF_SAMPLE  Sample a random minibatch from the replay buffer.

Inputs:
  buf       - replay buffer
  batchSize - number of samples

Outputs:
  obs, act, r, nextObs, done, expAct - sampled arrays
%}

    idx = randi(buf.count, [1, batchSize]);
    obs = buf.obs(:,idx);
    act = buf.act(:,idx);
    r   = buf.r(:,idx);
    nextObs = buf.nextObs(:,idx);
    done = buf.done(:,idx);
    expAct = buf.expAct(:,idx);
end


%% Functions for building actor network
function actorNet = build_actor_dlnet_from_supervised(supAgent, obsDim, actDim)
%{
BUILD_ACTOR_DLNET_FROM_SUPERVISED  Convert imitation learning network to actor network.

Supports:
- fitnet (MATLAB neural network toolbox)
- ridge regression
- fallback: small tanh MLP

Applies input/output preprocessing transformations so that the actor network
matches the supervised model exactly at initialization.

Inputs:
  supAgent - supervised agent struct
  obsDim   - observation dimension
  actDim   - action dimension

Output:
  actorNet - dlnetwork actor
%}

    if isfield(supAgent,'type') && strcmpi(supAgent.type,'fitnet') && isfield(supAgent,'net')
        net = supAgent.net;

        mu = getfield_safe(supAgent,'mu', zeros(obsDim,1));
        sg = getfield_safe(supAgent,'sg', ones(obsDim,1));
        mu = mu(:);
        sg = sg(:);
        sg(sg < 1e-8) = 1;

        Apre = diag(1./sg);
        bpre = -mu ./ sg;

        [Ain, bin] = input_affine_from_process(net, obsDim);
        Apre = Ain * Apre;
        bpre = Ain * bpre + bin;

        W1 = net.IW{1};
        b1 = net.b{1};
        W1eff = W1 * Apre;
        b1eff = b1 + W1 * bpre;

        L = net.numLayers;
        nHidden = L - 1;

        layers = [
            featureInputLayer(obsDim,'Normalization','none','Name','obs')
            fullyConnectedLayer(size(W1eff,1),'Name','fc1','Weights',W1eff,'Bias',b1eff)
            tanhLayer('Name','tanh1')
        ];

        for i = 2:nHidden
            Wi = net.LW{i, i-1};
            bi = net.b{i};
            layers = [layers
                fullyConnectedLayer(size(Wi,1),'Name',sprintf('fc%d',i),'Weights',Wi,'Bias',bi)
                tanhLayer('Name',sprintf('tanh%d',i))
            ];
        end

        Wout = net.LW{L, L-1};
        bout = net.b{L};

        [Aout, boutAff] = output_reverse_affine_from_process(net, actDim);
        WoutEff = Aout * Wout;
        boutEff = Aout * bout + boutAff;

        layers = [layers
            fullyConnectedLayer(actDim,'Name','act','Weights',WoutEff,'Bias',boutEff)
        ];

        actorNet = dlnetwork(layerGraph(layers));
        return;
    end

    if isfield(supAgent,'type') && strcmpi(supAgent.type,'ridge') && isfield(supAgent,'W')
        W = supAgent.W;
        mu = getfield_safe(supAgent,'mu', zeros(obsDim,1));
        sg = getfield_safe(supAgent,'sg', ones(obsDim,1));
        mu = mu(:);
        sg = sg(:);
        sg(sg < 1e-8) = 1;
        Wb = W ./ (sg.');
        bb = -Wb*mu;
        layers = [
            featureInputLayer(obsDim,'Normalization','none','Name','obs')
            fullyConnectedLayer(actDim,'Name','act','Weights',Wb,'Bias',bb)
        ];
        actorNet = dlnetwork(layerGraph(layers));
        return;
    end

    layers = [
        featureInputLayer(obsDim,'Normalization','none','Name','obs')
        fullyConnectedLayer(64,'Name','fc1')
        tanhLayer('Name','tanh1')
        fullyConnectedLayer(64,'Name','fc2')
        tanhLayer('Name','tanh2')
        fullyConnectedLayer(actDim,'Name','act')
    ];
    actorNet = dlnetwork(layerGraph(layers));
end

function v = getfield_safe(s, name, default)
%{
GETFIELD_SAFE  Return struct field if it exists, otherwise default value.

Inputs:
  s       - struct
  name    - field name
  default - fallback value

Output:
  v - field value or default
%}

    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        v = s.(name);
    else
        v = default;
    end
end

function [A, b] = input_affine_from_process(net, obsDim)
%{
INPUT_AFFINE_FROM_PROCESS  Extract affine preprocessing from fitnet input.

Reconstructs the affine transformation applied by mapminmax or
removeconstantrows so that the supervised model can be replicated exactly.

Inputs:
  net    - fitnet network
  obsDim - observation dimension

Outputs:
  A, b - affine transform such that x_processed = A*x + b
%}

    A = eye(obsDim);
    b = zeros(obsDim,1);

    try
        fcns = net.inputs{1}.processFcns;
    catch
        fcns = {};
    end
    if isempty(fcns), return; end

    for k = 1:numel(fcns)
        f = fcns{k};
        if strcmpi(f, 'mapminmax')
            ps = get_process_settings(net.inputs{1}, k);
            if isstruct(ps) && all(isfield(ps, {'xoffset','gain','ymin'}))
                xoffset = ps.xoffset(:);
                gain    = ps.gain(:);
                ymin    = ps.ymin(:);
                Ak = diag(gain);
                bk = ymin - gain .* xoffset;
                A = Ak * A;
                b = Ak * b + bk;
            end
        elseif strcmpi(f, 'removeconstantrows')

            ps = get_process_settings(net.inputs{1}, k);
            keep = [];
            if isstruct(ps)
                if isfield(ps,'keepInd'), keep = ps.keepInd; end
                if isempty(keep) && isfield(ps,'keepRows'), keep = ps.keepRows; end
            end
            if ~isempty(keep) && numel(keep) == obsDim && all(keep(:)' == 1:obsDim)

            elseif ~isempty(keep)
                M = zeros(numel(keep), obsDim);
                for ii = 1:numel(keep)
                    M(ii, keep(ii)) = 1;
                end
                A = M * A;
                b = M * b;
            end
        end
    end
end

function [A, b] = output_reverse_affine_from_process(net, actDim)
%{
OUTPUT_REVERSE_AFFINE_FROM_PROCESS  Undo output preprocessing of fitnet.

Extracts inverse affine transform so that the actor network outputs match the
original supervised model outputs.

Inputs:
  net    - fitnet network
  actDim - action dimension

Outputs:
  A, b - affine transform such that y = A*y_processed + b
%}

    A = eye(actDim);
    b = zeros(actDim,1);

    outIdx = [];

    try
        if numel(net.outputs) >= 2
            outIdx = 2;
        else
            outIdx = 1;
        end
        fcns = net.outputs{outIdx}.processFcns;
    catch
        fcns = {};
    end
    if isempty(fcns), return; end


    for k = 1:numel(fcns)
        f = fcns{k};
        if strcmpi(f,'mapminmax')
            ps = get_process_settings(net.outputs{outIdx}, k);
            if isstruct(ps) && all(isfield(ps, {'xoffset','gain','ymin'}))
                xoffset = ps.xoffset(:);
                gain    = ps.gain(:);
                ymin    = ps.ymin(:);

                Ak = diag(1./gain);
                bk = xoffset - ymin ./ gain;
                A = Ak * A;
                b = Ak * b + bk;
            end
        end
    end
end

function ps = get_process_settings(ioStruct, idx)
%{
GET_PROCESS_SETTINGS  Retrieve preprocessing settings from fitnet I/O struct.

Inputs:
  ioStruct - input or output struct from fitnet
  idx      - index of process function

Output:
  ps - process settings struct or empty
%}

    ps = [];
    try
        if isfield(ioStruct, 'processSettings') && numel(ioStruct.processSettings) >= idx
            ps = ioStruct.processSettings{idx};
            return;
        end
    catch
    end
    try
        if isfield(ioStruct, 'processParams') && numel(ioStruct.processParams) >= idx
            ps = ioStruct.processParams{idx};
            return;
        end
    catch
    end
end

%% Functions for creating critic networks
function criticNet = build_critic_dlnet(inDim, hidden)
%{
BUILD_CRITIC_DLNET  Create the neural network for a critic

Inputs:
  inDim  - Input feature dimension
  hidden - Number of hidden units

Output:
  criticNet - dlnetwork with two tanh hidden layers and scalar output
%}
    layers = [
        featureInputLayer(inDim,'Normalization','none','Name','in')
        fullyConnectedLayer(hidden,'Name','fc1')
        tanhLayer('Name','tanh1')
        fullyConnectedLayer(hidden,'Name','fc2')
        tanhLayer('Name','tanh2')
        fullyConnectedLayer(1,'Name','q')
    ];
    criticNet = dlnetwork(layerGraph(layers));
end

%% General helper functions
function y = clamp_dl(x, lo, hi)
%{
CLAMP_DL  Clamp dlarray x elementwise to [lo, hi].

Helper function for actor_gradients_td3bc. Is used to ensure uMin < action < uMax

Inputs:
  x  - dlarray
  lo - lower bounds
  hi - upper bounds

Output:
  y - clamped dlarray
%}

    lo = dlarray(single(lo), 'CB');
    hi = dlarray(single(hi), 'CB');
    y = min(max(x, lo), hi);
end

function sharedEnvOpts = computeStateScalesFromMPCbounds(mpc, sharedEnvOpts)
%{
COMPUTESTATESCALESFROMMPC  Add normalization scales to sharedEnvOpts.

Helper function for the reward function. Extracts state bounds from an MPC struct 
and computes scales for: position, velocity, angle, and angular rate.

Inputs:
  mpc            - struct with x_min, x_max (state bounds)
  sharedEnvOpts  - struct to extend

Output:
  sharedEnvOpts  - struct with PosScale, VelScale, PhiScale, WScale
%}

    % Unpack values for readable code
    p_x_min = mpc.x_min(1);  p_x_max = mpc.x_max(1);
    p_z_min = mpc.x_min(2);  p_z_max = mpc.x_max(2);
    phi_min = mpc.x_min(3);  phi_max = mpc.x_max(3);
    v_x_min = mpc.x_min(4);  v_x_max = mpc.x_max(4);
    v_z_min = mpc.x_min(5);  v_z_max = mpc.x_max(5);
    w_min   = mpc.x_min(6);  w_max   = mpc.x_max(6);

    % Position scale (both x and z direction)
    if ~(isinf(p_x_min) || isinf(p_x_max) || isinf(p_z_min) || isinf(p_z_max))
        sharedEnvOpts.PosScale = max(p_x_max - p_x_min, p_z_max - p_z_min);
    else
        sharedEnvOpts.PosScale = 1;
    end

    % Velocity scale (both x and z direction)
    if ~(isinf(v_x_min) || isinf(v_x_max) || isinf(v_z_min) || isinf(v_z_max))
        sharedEnvOpts.VelScale = max(v_x_max - v_x_min, v_z_max - v_z_min);
    else
        sharedEnvOpts.VelScale = 1;
    end

    % Rotatig Angle scale 
    if ~(isinf(phi_min) || isinf(phi_max))
        sharedEnvOpts.PhiScale = phi_max - phi_min;
    else
        sharedEnvOpts.PhiScale = 1;
    end

    % Angulare velocity scale
    if ~(isinf(w_min) || isinf(w_max))
        sharedEnvOpts.WScale = w_max - w_min;
    else
        sharedEnvOpts.WScale = 1;
    end

end
