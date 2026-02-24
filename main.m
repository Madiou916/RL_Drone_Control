%% Start with a clean workspace and command window and give location of helper functions
clear; clc; close all; % Clean workspace and command window
addpath('pipeline_steps') % Give location of the functions containing the pipeline steps
addpath('general_helpers'); % Give location of general helper functions

%% Step 1a: Create the drone model and MPC
% Creation of 2D drone model
Ts = 0.05; % sampling time
params.m   = 1.0; % kg, drone mass
params.Iyy = 0.02; % kg * m^2, moment of inertia of drone around y-axis
params.g   = 9.81; % m/s^2 graviational constant
sys = step1a_create_planar_quadrotor(Ts, params);

% Creation of MPC object
mpcOpts.Np = 100; % Prediction horizon
mpcOpts.Nc = 25; % Control horizon. Note: Nc =< Np is necesary
mpcOpts.Q  = diag([10 4 90 3 3 12]);
mpcOpts.R  = diag([0.07 0.02]);
mpcOpts.u_min = [-1; -0.5];
mpcOpts.u_max = [ 1;  0.5];
mpcOpts.x_min = [-3; 0; -deg2rad(50); -1.5; -2.5; -2];
mpcOpts.x_max = [3; 3.1; deg2rad(50); 1.5; 2.5; 2];
mpc = step1a_create_mpc_planar_quadrotor(sys, mpcOpts);

save('models/2D_drone_ss_model.mat', 'sys'); 
save('models/2D_drone_mpc.mat', 'mpc');

%% Step 1b: Test the MPC 
if ~exist('sys', 'var') 
    load('models/2D_drone_ss_model.mat', 'sys'); 
end

if ~exist('mpc', 'var')
    load('models/2D_drone_mpc.mat', 'mpc');
end

x0 = zeros(sys.nx,1);

refDemo = [2.0; 2.0];
Tsteps = 100;
[Xmpc, ~, ~] = simulate_closed_loop(sys, @(x) mpc.step(x, refDemo), x0, Tsteps);

figure;
plot(Xmpc(1,:), Xmpc(2,:), 'LineWidth', 1.8); hold on;
plot(refDemo(1), refDemo(2), 'x', 'MarkerSize', 10, 'LineWidth', 2);
grid on;
xlabel('x [m]');
ylabel('z [m]');
title('MPC trajectory in x-z');
legend('MPC path','Reference','Location','best');
drawnow

%% Step 2a: Collect MPC expert data and train the neural network (policy network)
if ~exist('sys', 'var') 
    load('models/2D_drone_ss_model.mat', 'sys'); 
end

if ~exist('mpc', 'var')
    load('models/2D_drone_mpc.mat', 'mpc');
end

collect_mpc_data = false;
if collect_mpc_data
    dataOpts.nEpisodes     = 2;
    dataOpts.episodeLength = 100;
    dataOpts.x0            = zeros(sys.nx,1);
    dataOpts.savePath      = 'data/mpc_dataset.mat';
    
    dataset = step2a_collect_mpc_data(sys, mpc, dataOpts);
end

trainOpts.hiddenSizes   = [40 40];
trainOpts.maxEpochs     = 300;
trainOpts.trainFraction = 0.85;
load('data/mpc_dataset.mat','dataset')
agentSup = step2a_train_supervised_agent(dataset, trainOpts);
save('models/imitation_learned_agent.mat', 'agentSup'); 
fprintf('Trained supervised agent type: %s\n', agentSup.type);
fprintf('Validation MSE (if available): %.6f\n', agentSup.valMSE);

%% Step 2b: Compare performance NN to expert (MPC)
if ~exist('sys', 'var') 
    load('models/2D_drone_ss_model.mat', 'sys'); 
end

if ~exist('mpc', 'var')
    load('models/2D_drone_mpc.mat', 'mpc');
end

if ~exist('agentSup', 'var') 
    load('models/imitation_learned_agent.mat', 'agentSup'); 
end

refTest = [-1.8; 2.2];
Tsteps = 100;
x0 = zeros(sys.nx,1);

[Xmpc2, ~, ~] = simulate_closed_loop(sys, @(x) mpc.step(x, refTest), x0, Tsteps);
[Xsup2, ~, ~] = simulate_closed_loop(sys, @(x) sup_step(agentSup, x, refTest, mpc), x0, Tsteps);

figure;
plot(Xmpc2(1,:), Xmpc2(2,:), 'LineWidth', 1.8); hold on;
plot(Xsup2(1,:),  Xsup2(2,:),  '--', 'LineWidth', 1.8);
plot(refTest(1), refTest(2), 'x', 'MarkerSize', 10, 'LineWidth', 2);
grid on;
xlabel('x [m]');
ylabel('z [m]');
title('Trajectory comparison: MPC vs Supervised');
legend('MPC','Supervised','Reference','Location','best');
drawnow
%% Step 3a: Finetuning
if ~exist('sys', 'var') 
    load('models/2D_drone_ss_model.mat', 'sys'); 
end

if ~exist('mpc', 'var')
    load('models/2D_drone_mpc.mat', 'mpc');
end

if ~exist('agentSup', 'var') 
    load('models/imitation_learned_agent.mat', 'agentSup'); 
end

x0 = zeros(sys.nx,1);
create_new_buffer = false;

[agentNom, agentDist] = step3a_train_RL_agents(sys, mpc, agentSup, x0, create_new_buffer);
save('models/agentNominal.mat', 'agentNom'); save('models/agentDisturbed.mat', 'agentDist');
%%
load('data/buffer.mat', 'buf')
buf_bar = buf.obs';
max(abs(buf_bar))
%% Step 3b: Compare results of finetuned agent and MPC
% Load the agents
if ~exist('agentNom', 'var') 
    agentNomData = load('agentNominal.mat'); 
    agentNom = agentNomData.agentNom;
end

if ~exist('agentDist', 'var')
    agentDistData = load('agentDisturbed.mat');
    agentDist = agentDistData.agentDist;
end

evalRefs  = 1;
evalSteps = 100;

fprintf('\n Start Evaluation for %d references, %d steps) \n', evalRefs, evalSteps);

statsNomInNom  = evaluate_agent(sys, mpc, agentNom,  evalRefs, evalSteps);
statsNomInDist = evaluate_agent(sys, mpc, agentNom,  evalRefs, evalSteps);
statsDisInNom  = evaluate_agent(sys, mpc, agentDist, evalRefs, evalSteps);
statsDisInDist = evaluate_agent(sys, mpc, agentDist, evalRefs, evalSteps);

fprintf('Agent trained NOMINAL | Eval NOMINAL   : AvgReturn %.3f | CrashRate %.2f | AvgLen %.1f\n', ...
    statsNomInNom.avgReturn, statsNomInNom.crashRate, statsNomInNom.avgLen);
fprintf('Agent trained NOMINAL | Eval DISTURBED : AvgReturn %.3f | CrashRate %.2f | AvgLen %.1f\n', ...
    statsNomInDist.avgReturn, statsNomInDist.crashRate, statsNomInDist.avgLen);
fprintf('Agent trained DISTURB | Eval NOMINAL   : AvgReturn %.3f | CrashRate %.2f | AvgLen %.1f\n', ...
    statsDisInNom.avgReturn, statsDisInNom.crashRate, statsDisInNom.avgLen);
fprintf('Agent trained DISTURB | Eval DISTURBED : AvgReturn %.3f | CrashRate %.2f | AvgLen %.1f\n', ...
    statsDisInDist.avgReturn, statsDisInDist.crashRate, statsDisInDist.avgLen);

%% Helper functions
function [Xlog, Ulog, t] = simulate_closed_loop(sys, controllerFcn, x0, Tsteps)
%{
SIMULATE_CLOSED_LOOP   Runs a discrete‑time closed‑loop simulation

Simulates the system dynamics for a given number of steps using the user‑provided controller 
function. This function can theoretically be any function, but this simulation is only build for
mpc.step function and the sup_step function. X and U are fully together with a time vector

Inputs:
  sys          - system struct with fields A, B, nx, nu, Ts
  controllerFcn- function handle u = controllerFcn(x)
  x0           - initial state
  Tsteps       - number of simulation steps

Outputs:
  Xlog         - logged state trajectory (nx × (Tsteps+1))
  Ulog         - logged input trajectory (nu × Tsteps)
  t            - time vector corresponding to the simulation
%}
    nx = sys.nx; nu = sys.nu;
    Xlog = zeros(nx, Tsteps+1);
    Ulog = zeros(nu, Tsteps);
    Xlog(:,1) = x0(:);

    for k = 1:Tsteps
        x = Xlog(:,k);
        u = controllerFcn(x);
        u = u(:);
        Ulog(:,k) = u;
        Xlog(:,k+1) = sys.A*x + sys.B*u;
    end

    t = (0:Tsteps) * sys.Ts;
end

function u = sup_step(agent, x, ref2, mpc)
%{
SUP_STEP  Wrapper around sup_predict_numeric

Ensures that the calculated u values by the neural network are within feasible bounds of the drone.
u values are clipped between values that are defined in the mpc object.

Inputs:
    agent - neural network of the agent
    x - current state vector
    ref2 - reference to fly to
    mpcOpts - options object given by the MPC (this contains the boundaries of the drone)

Output:
    u - clipped control inputs
    infor
%}
    u = sup_predict_numeric(agent, x, ref2);
    umin = mpc.u_min;
    umax = mpc.u_max;
    u = min(max(u, umin), umax);
end
