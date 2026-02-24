function agent = step2a_train_supervised_agent(dataset, opts)
%{
STEP2A_TRAIN_SUPERVISED_AGENT   Trains the agent using imitation learning

Trains a neural network using MATLAB fitnet to imitate the expert (MPC) control actions. This is
done by supervised learning on pairs of observation vectors and actuator vectors. The resulting
dataset is shuffled, split into training and validation subsets, normalized, and used to fit
a regression network. The resulting agent structure contains the trained network, 
normalization parameters, and a prediction handle.

Inputs:
  dataset   - struct with fields:
                X : observation matrix
                Y : MPC control valus
  opts      - struct with training options:
                trainFraction : fraction of samples used for training
                hiddenSizes   : vector of hidden-layer sizes for fitnet
                maxEpochs     : maximum number of training epochs

Outputs:
  agent     - struct containing the trained supervised policy:
                type    : identifier ('fitnet')
                net     : trained neural network
                mu, sg  : normalization mean and std of training states
                valMSE  : validation mean-squared error
                predict : function handle for policy evaluation
%}

    rng(11);

    X = dataset.X;
    Y = dataset.Y;
    N = size(X,2);

    % Shuffle dataset
    p = randperm(N);
    X = X(:,p);
    Y = Y(:,p);

    % Divide dataset in training and validation set
    Ntr = max(1, floor(opts.trainFraction * N));
    Xtr = X(:,1:Ntr);  Ytr = Y(:,1:Ntr);
    Xva = X(:,Ntr+1:end); Yva = Y(:,Ntr+1:end);

    % Normalization of state vector data
    mu = mean(Xtr, 2);
    sg = std(Xtr, 0, 2);
    sg(sg < 1e-8) = 1;

    XtrN = (Xtr - mu) ./ sg;
    XvaN = (Xva - mu) ./ sg;

    % Setup for fitnet training
    net = fitnet(opts.hiddenSizes, 'trainlm');
    net.trainParam.epochs = opts.maxEpochs;
    net.trainParam.showWindow = false;

    net.divideFcn = 'divideind';
    net.divideParam.trainInd = 1:size(XtrN,2);
    net.divideParam.valInd   = [];
    net.divideParam.testInd  = [];

    % Actual training of the neural network using fitnet
    net = train(net, XtrN, Ytr);

    % Calculation of MSE
    if ~isempty(XvaN)
        YhatVa = net(XvaN);
        valMSE = mean((YhatVa - Yva).^2, 'all');
    else
        valMSE = NaN;
    end

    agent.type = 'fitnet';
    agent.net  = net;
    agent.mu   = mu;
    agent.sg   = sg;
    agent.valMSE = valMSE;

    agent.predict = @(x, ref2) predict_nn(agent, x, ref2);
end

function u = predict_nn(agent, x, ref2)
%{
PREDICT_NN   Calculates the control input from the imitation learned agent 

Computes the control input from the imitation learned agent based on the current state vector and
reference value

Inputs:
  agent   - IL trained agent
  x       - current system state
  ref2    - reference signal (passed to make_obs)

Outputs:
  u       - control input predicted by the IL agent
%}

    feat = make_obs(x, ref2);
    featN = (feat - agent.mu) ./ agent.sg;
    u = agent.net(featN);
    u = u(:);
end

