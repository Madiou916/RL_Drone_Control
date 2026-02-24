function logs = plot_rl_compare_trajectory(ref, varargin)
%PLOT_RL_COMPARE_TRAJECTORY
% Single-trajectory mode (backward compatible): same behavior as before.
%
% NEW: Multi-rollout summary mode
%   - Runs NumRollouts rollouts for each disturbance scale in DistScaleList
%   - Computes nearness metrics of each controller trajectory to NOMINAL MPC baseline
%   - Returns:
%       logs.rolloutTable  (one row per rollout/controller/scale)
%       logs.summaryTable  (mean/std + crash-rate per controller/scale)
%       logs.mpcNominal    (baseline trajectory in nominal env)
%   - Produces a report-friendly summary plot (metrics vs disturbance scale)
%
% Usage examples:
%   % Summary mode (10 rollouts, 5 disturbance scales)
%   plot_rl_compare_trajectory([1;1], 'Disturbed', true, ...
%       'NumRollouts', 10, 'DistScaleList', [0.25 0.5 1 1.5 2], ...
%       'DoPlot', true, 'ShowExampleTrajectories', false);
%
%   % Also show one example trajectory (chosen scale/rollout)
%   plot_rl_compare_trajectory([1;1], 'Disturbed', true, ...
%       'NumRollouts', 10, 'DistScaleList', [0.25 0.5 1 1.5 2], ...
%       'ShowExampleTrajectories', true, 'ExampleDistScaleIdx', 3, 'ExampleRolloutIdx', 1);

    ref = ref(:);
    if numel(ref) ~= 2
        error('ref must be 2x1: [xref; zref].');
    end

    p = inputParser;
    p.addParameter('ResultsFile', 'rl_compare_nominal_vs_disturbed.mat', @(s)ischar(s)||isstring(s));
    p.addParameter('Tsteps', 200, @(x)isnumeric(x)&&isscalar(x)&&x>0);
    p.addParameter('x0', [], @(x)isnumeric(x));
    p.addParameter('Disturbed', false, @(x)islogical(x)&&isscalar(x));
    p.addParameter('DisturbanceSeed', 31337, @(x)isnumeric(x)&&isscalar(x));
    p.addParameter('DistStd', [], @(x)isnumeric(x));
    p.addParameter('DistBiasStd', [], @(x)isnumeric(x));
    p.addParameter('DistClip', [], @(x)isnumeric(x));
    p.addParameter('AddNominalMPCBaseline', true, @(x)islogical(x)&&isscalar(x));
    p.addParameter('DoPlot', true, @(x)islogical(x)&&isscalar(x));
    p.addParameter('DoTimePlots', true, @(x)islogical(x)&&isscalar(x));

    % --- NEW summary-mode options ---
    p.addParameter('NumRollouts', 10, @(x)isnumeric(x)&&isscalar(x)&&x>=1);
    p.addParameter('DistScaleList', [0.25 0.5 1 1.5 2], @(x)isnumeric(x)&&isvector(x)&&numel(x)>=1);
    p.addParameter('DoSummaryPlot', true, @(x)islogical(x)&&isscalar(x));
    p.addParameter('SummaryMetric', 'PosRMSE', @(s)ischar(s)||isstring(s));
    p.addParameter('SummaryFigFile', '', @(s)ischar(s)||isstring(s)); % optional export path
    p.addParameter('ShowExampleTrajectories', false, @(x)islogical(x)&&isscalar(x));
    p.addParameter('ExampleDistScaleIdx', 3, @(x)isnumeric(x)&&isscalar(x)&&x>=1);
    p.addParameter('ExampleRolloutIdx', 1, @(x)isnumeric(x)&&isscalar(x)&&x>=1);
    p.parse(varargin{:});
    args = p.Results;

    if exist(args.ResultsFile,'file') ~= 2
        error('Results file not found: %s', args.ResultsFile);
    end

    S = load(args.ResultsFile, 'results');
    results = S.results;

   Ts = 0.05;
params.m   = 1.0;
params.Iyy = 0.02;
params.g   = 9.81;

[sys, params] = create_planar_quadrotor(Ts, params);

mpcOpts.Np = 180;
mpcOpts.Nc = 25;
mpcOpts.Q  = diag([10 4 90 3 3 12]);
mpcOpts.R  = diag([0.07 0.02]);
mpcOpts.u_min = [-0.7*params.m*params.g; -0.5];
mpcOpts.u_max = [ 0.7*params.m*params.g;  0.5];
mpcOpts.useTerminalCost = true;

mpc = create_mpc_planar_quadrotor(sys, mpcOpts);

    if isempty(args.x0)
        x0 = zeros(sys.nx,1);
    else
        x0 = args.x0(:);
    end

    if ~isfield(results,'supAgent') || isempty(results.supAgent)
        error('results.supAgent missing in %s', args.ResultsFile);
    end
    supAgent  = results.supAgent;

    if ~isfield(results,'agentNominal') || isempty(results.agentNominal)
        error('results.agentNominal missing in %s', args.ResultsFile);
    end
    if ~isfield(results,'agentDisturbed') || isempty(results.agentDisturbed)
        error('results.agentDisturbed missing in %s', args.ResultsFile);
    end
    rlNom  = results.agentNominal;
    rlDist = results.agentDisturbed;

    % Disturbance "base" options (scale factors will multiply these)
    distBase = struct();
    distBase.seed = args.DisturbanceSeed;

    % Match prior defaults if disturbed
    if isempty(args.DistStd),     baseStd  = [0.006; 0.006; 0.00]; else, baseStd  = args.DistStd(:);     end
    if isempty(args.DistBiasStd), baseBias = [0.10;  0.10;  0.00]; else, baseBias = args.DistBiasStd(:); end
    if isempty(args.DistClip),    baseClip = [0.03;  0.03;  0.00]; else, baseClip = args.DistClip(:);    end
    distBase.DistStd     = baseStd;
    distBase.DistBiasStd = baseBias;
    distBase.DistClip    = baseClip;

    % Controller wrappers
    ctrlMPC  = @(x) mpc.step(x, ref);
    ctrlSUP  = @(x) sup_step(supAgent, x, ref, mpc);
    ctrlRLN  = @(x) rl_step(rlNom,  x, ref, mpc);
    ctrlRLD  = @(x) rl_step(rlDist, x, ref, mpc);

    % Decide mode
    multiMode = (args.NumRollouts > 1) || (numel(args.DistScaleList) > 1);

    % ==============================================================
    % BASELINE: NOMINAL MPC (always computed if we are doing comparisons)
    % ==============================================================
    XmpcNom = []; UmpcNom = []; tNom = []; crashedNom = false;
    if args.AddNominalMPCBaseline || multiMode
        [XmpcNom, UmpcNom, tNom, crashedNom] = simulate_closed_loop_nominal(sys, ctrlMPC, x0, args.Tsteps);
    end

    % ==============================================================
    % MULTI-ROLLOUT SUMMARY MODE
    % ==============================================================
    if multiMode
        distScales = args.DistScaleList(:)';
        nS = numel(distScales);
        nR = args.NumRollouts;

        if isempty(XmpcNom)
            error('Nominal MPC baseline is required for summary comparisons. Set AddNominalMPCBaseline=true.');
        end

        % Preallocate row-wise table construction
        rows = cell(nS*nR*4, 1);
        idx = 0;

        % Optionally store one example set of trajectories for plotting
        ex = struct('have',false,'scale',[],'rollout',[], ...
            'Xmpc',[],'Xsup',[],'Xrn',[],'Xrd',[], ...
            'Umpc',[],'Usup',[],'Urn',[],'Urd',[], ...
            'tM',[],'tS',[],'tN',[],'tD',[], ...
            'crM',false,'crS',false,'crN',false,'crD',false);

        exScaleIdx = min(max(1, round(args.ExampleDistScaleIdx)), nS);
        exRollIdx  = min(max(1, round(args.ExampleRolloutIdx)), nR);

        for iS = 1:nS
            s = distScales(iS);

            distLvl = distBase;
            distLvl.DistStd     = distBase.DistStd     * s;
            distLvl.DistBiasStd = distBase.DistBiasStd * s;
            distLvl.DistClip    = distBase.DistClip    * s;

            for iR = 1:nR
                distLvl.seed = args.DisturbanceSeed + (iS-1)*1000 + iR;

                simLvl = @(ctrl) simulate_closed_loop_disturbed(sys, ctrl, x0, args.Tsteps, distLvl);

                [Xmpc, Umpc, tM, crM] = simLvl(ctrlMPC);
                [Xsup, Usup, tS, crS] = simLvl(ctrlSUP);
                [Xrn,  Urn,  tN, crN] = simLvl(ctrlRLN);
                [Xrd,  Urd,  tD, crD] = simLvl(ctrlRLD);

                % Metrics vs NOMINAL MPC baseline
                mM = nearness_metrics(sys, XmpcNom, Xmpc);
                mS = nearness_metrics(sys, XmpcNom, Xsup);
                mN = nearness_metrics(sys, XmpcNom, Xrn);
                mD = nearness_metrics(sys, XmpcNom, Xrd);

                idx = idx + 1; rows{idx} = mk_row(s, iR, "MPC (disturbed)",         mM, crM);
                idx = idx + 1; rows{idx} = mk_row(s, iR, "Supervised",              mS, crS);
                idx = idx + 1; rows{idx} = mk_row(s, iR, "RL (trained nominal)",    mN, crN);
                idx = idx + 1; rows{idx} = mk_row(s, iR, "RL (trained disturbed)",  mD, crD);

                if args.ShowExampleTrajectories && (iS == exScaleIdx) && (iR == exRollIdx) && ~ex.have
                    ex.have = true;
                    ex.scale = s; ex.rollout = iR;
                    ex.Xmpc = Xmpc; ex.Umpc = Umpc; ex.tM = tM; ex.crM = crM;
                    ex.Xsup = Xsup; ex.Usup = Usup; ex.tS = tS; ex.crS = crS;
                    ex.Xrn  = Xrn;  ex.Urn  = Urn;  ex.tN = tN; ex.crN = crN;
                    ex.Xrd  = Xrd;  ex.Urd  = Urd;  ex.tD = tD; ex.crD = crD;
                end
            end
        end

        rolloutTbl = vertcat(rows{1:idx});
        rolloutTbl = sortrows(rolloutTbl, {'DistScale','Controller','Rollout'});

        % Summary statistics per (DistScale, Controller)
        sumTbl = groupsummary(rolloutTbl, {'DistScale','Controller'}, {'mean','std'}, ...
            {'PosRMSE','MaxPosDev','FinalPosDev','IAEpos','StepsCompared'});
        crashTbl = groupsummary(rolloutTbl, {'DistScale','Controller'}, 'mean', 'Crashed');
        crashTbl.Properties.VariableNames{'mean_Crashed'} = 'CrashRate';

        % Join crash-rate in
        sumTbl = outerjoin(sumTbl, crashTbl(:,{'DistScale','Controller','CrashRate'}), ...
            'Keys',{'DistScale','Controller'}, 'MergeKeys',true);

        % Improve readability: rename some columns
        sumTbl = renamevars(sumTbl, ...
            {'mean_PosRMSE','std_PosRMSE','mean_MaxPosDev','std_MaxPosDev','mean_FinalPosDev','std_FinalPosDev', ...
             'mean_IAEpos','std_IAEpos','mean_StepsCompared','std_StepsCompared'}, ...
            {'PosRMSE_mean','PosRMSE_std','MaxPosDev_mean','MaxPosDev_std','FinalPosDev_mean','FinalPosDev_std', ...
             'IAEpos_mean','IAEpos_std','Steps_mean','Steps_std'});

        % Logs
        logs = struct();
        logs.ref = ref;
        logs.mpcNominal = struct('X',XmpcNom,'U',UmpcNom,'t',tNom,'crashed',crashedNom);
        logs.rolloutTable = rolloutTbl;
        logs.summaryTable = sortrows(sumTbl, {'DistScale','PosRMSE_mean'});

        % Print summary table
        disp('--- Summary vs NOMINAL MPC baseline (position trajectory: x,z) ---');
        disp(logs.summaryTable);

        % Plot: report-friendly summary
        if args.DoPlot && args.DoSummaryPlot
            plot_summary_vs_disturbance(logs.summaryTable, string(args.SummaryMetric), ref, distScales);

            if ~isempty(args.SummaryFigFile)
                exportgraphics(gcf, args.SummaryFigFile);
            end
        end

        % Optional: show one example trajectory figure (old style, but single rollout)
        if args.DoPlot && args.ShowExampleTrajectories && ex.have
            figTitle = sprintf('Example trajectories (scale=%.3g, rollout=%d)', ex.scale, ex.rollout);
            figure('Name', figTitle, 'NumberTitle', 'off', 'Color', 'w'); hold on; grid on;

            plot(XmpcNom(1,:), XmpcNom(2,:), 'LineWidth', 2.6); % nominal MPC baseline
            plot(ex.Xmpc(1,:), ex.Xmpc(2,:), 'LineWidth', 1.8);
            plot(ex.Xsup(1,:), ex.Xsup(2,:), '--', 'LineWidth', 1.8);
            plot(ex.Xrn(1,:),  ex.Xrn(2,:),  '-.', 'LineWidth', 1.8);
            plot(ex.Xrd(1,:),  ex.Xrd(2,:),  ':',  'LineWidth', 2.2);
            plot(ref(1), ref(2), 'x', 'MarkerSize', 10, 'LineWidth', 2);

            xlabel('x [m]'); ylabel('z [m]');
            title(figTitle);
            legend({'MPC (nominal env)','MPC (disturbed)','Supervised','RL (trained nominal)','RL (trained disturbed)','Reference'}, ...
                'Location','best');

            if any([crashedNom ex.crM ex.crS ex.crN ex.crD])
                txt = sprintf('Crash: MPCnom=%d, MPC=%d, SUP=%d, RLnom=%d, RLdist=%d', ...
                    crashedNom, ex.crM, ex.crS, ex.crN, ex.crD);
                annotation('textbox',[0.15 0.01 0.7 0.05],'String',txt,'EdgeColor','none','HorizontalAlignment','center');
            end
        end

        return;
    end

    % ==============================================================
    % SINGLE-TRAJECTORY MODE (original behavior)
    % ==============================================================
    distOpts = struct();
    distOpts.seed = args.DisturbanceSeed;

    if args.Disturbed
        distOpts.DistStd     = distBase.DistStd;
        distOpts.DistBiasStd = distBase.DistBiasStd;
        distOpts.DistClip    = distBase.DistClip;
        simFcn = @(ctrl) simulate_closed_loop_disturbed(sys, ctrl, x0, args.Tsteps, distOpts);
        figTitle = 'Trajectories (DISTURBED environment)';
    else
        distOpts.DistStd = [0;0;0];
        distOpts.DistBiasStd = [0;0;0];
        distOpts.DistClip = [0;0;0];
        simFcn = @(ctrl) simulate_closed_loop_nominal(sys, ctrl, x0, args.Tsteps);
        figTitle = 'Trajectories (NOMINAL environment)';
    end

    [Xmpc, Umpc, tM, crashedM] = simFcn(ctrlMPC);
    [Xsup, Usup, tS, crashedS] = simFcn(ctrlSUP);
    [Xrn,  Urn,  tN, crashedN] = simFcn(ctrlRLN);
    [Xrd,  Urd,  tD, crashedD] = simFcn(ctrlRLD);

    logs = struct();
    logs.t = tM;
    logs.ref = ref;
    logs.mpc    = struct('X',Xmpc,'U',Umpc,'t',tM,'crashed',crashedM);
    logs.sup    = struct('X',Xsup,'U',Usup,'t',tS,'crashed',crashedS);
    logs.rlNom  = struct('X',Xrn,'U',Urn,'t',tN,'crashed',crashedN);
    logs.rlDist = struct('X',Xrd,'U',Urd,'t',tD,'crashed',crashedD);

    if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
        logs.mpcNominal = struct('X',XmpcNom,'U',UmpcNom,'t',tNom,'crashed',crashedNom);
    else
        logs.mpcNominal = [];
    end

    if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
        logs.nearnessTable = make_nearness_table(sys, XmpcNom, ...
            struct('name','MPC (disturbed)',        'X',Xmpc,'crashed',crashedM), ...
            struct('name','Supervised',            'X',Xsup,'crashed',crashedS), ...
            struct('name','RL (trained nominal)',  'X',Xrn, 'crashed',crashedN), ...
            struct('name','RL (trained disturbed)','X',Xrd, 'crashed',crashedD) );
    else
        logs.nearnessTable = [];
    end

    if ~args.DoPlot
        return;
    end

    % --- Figure 1: x-z trajectory ---
    figure('Name', figTitle, 'NumberTitle', 'off', 'Color', 'w');
    hold on; grid on;

    if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
        plot(XmpcNom(1,:), XmpcNom(2,:), 'LineWidth', 2.6); % nominal MPC baseline
    end

    plot(Xmpc(1,:), Xmpc(2,:), 'LineWidth', 1.8);
    plot(Xsup(1,:), Xsup(2,:), '--', 'LineWidth', 1.8);
    plot(Xrn(1,:),  Xrn(2,:),  '-.', 'LineWidth', 1.8);
    plot(Xrd(1,:),  Xrd(2,:),  ':',  'LineWidth', 2.2);
    plot(ref(1), ref(2), 'x', 'MarkerSize', 10, 'LineWidth', 2);

    xlabel('x [m]'); ylabel('z [m]');
    title(figTitle);

    if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
        legend({'MPC (nominal env)','MPC (this env)','Supervised','RL (trained nominal)','RL (trained disturbed)','Reference'}, 'Location','best');
    else
        legend({'MPC','Supervised','RL (trained nominal)','RL (trained disturbed)','Reference'}, 'Location','best');
    end

    if any([crashedNom crashedM crashedS crashedN crashedD])
        if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
            txt = sprintf('Crash: MPCnom=%d, MPC=%d, SUP=%d, RLnom=%d, RLdist=%d', crashedNom, crashedM, crashedS, crashedN, crashedD);
        else
            txt = sprintf('Crash: MPC=%d, SUP=%d, RLnom=%d, RLdist=%d', crashedM, crashedS, crashedN, crashedD);
        end
        annotation('textbox',[0.15 0.01 0.7 0.05],'String',txt,'EdgeColor','none','HorizontalAlignment','center');
    end

    if ~isempty(logs.nearnessTable)
        disp('--- Nearness to NOMINAL MPC baseline (position trajectory: x,z) ---');
        disp(logs.nearnessTable);
    end

    if ~args.DoTimePlots
        return;
    end

    % --- Figure 2: states vs time ---
    figure('Name','States vs time','NumberTitle','off', 'Color', 'w');
    stateNames = {'x [m]','z [m]','\theta [rad]','\dot{x} [m/s]','\dot{z} [m/s]','\dot{\theta} [rad/s]'};

    for i = 1:sys.nx
        subplot(3,2,i); hold on; grid on;

        if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
            plot(tNom, XmpcNom(i,:), 'LineWidth', 2.0);
        end

        plot(tM, Xmpc(i,:), 'LineWidth', 1.5);
        plot(tS, Xsup(i,:), '--', 'LineWidth', 1.5);
        plot(tN, Xrn(i,:),  '-.', 'LineWidth', 1.5);
        plot(tD, Xrd(i,:),  ':',  'LineWidth', 1.8);

        if i == 1
            yline(ref(1), ':', 'LineWidth', 1.2);
        elseif i == 2
            yline(ref(2), ':', 'LineWidth', 1.2);
        end

        xlabel('t [s]'); ylabel(stateNames{i});
        if i == 1
            if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(XmpcNom)
                legend({'MPC nom','MPC','Supervised','RLnom','RLdist','ref'}, 'Location','best');
            else
                legend({'MPC','Supervised','RLnom','RLdist','ref'}, 'Location','best');
            end
        end
    end

    % --- Figure 3: inputs vs time ---
    figure('Name','Inputs vs time','NumberTitle','off', 'Color', 'w');
    uNames = {'u_1','u_2'};

    tUM = tM(1:end-1);
    tUS = tS(1:end-1);
    tUN = tN(1:end-1);
    tUD = tD(1:end-1);
    if args.Disturbed && args.AddNominalMPCBaseline && ~isempty(UmpcNom)
        tUNom = tNom(1:end-1);
    else
        tUNom = [];
    end

    for i = 1:sys.nu
        subplot(sys.nu,1,i); hold on; grid on;

        if ~isempty(tUNom)
            plot(tUNom, UmpcNom(i,:), 'LineWidth', 2.0);
        end

        plot(tUM, Umpc(i,:), 'LineWidth', 1.5);
        plot(tUS, Usup(i,:), '--', 'LineWidth', 1.5);
        plot(tUN, Urn(i,:),  '-.', 'LineWidth', 1.5);
        plot(tUD, Urd(i,:),  ':',  'LineWidth', 1.8);

        xlabel('t [s]'); ylabel(uNames{i});
        if i == 1
            if ~isempty(tUNom)
                legend({'MPC nom','MPC','Supervised','RLnom','RLdist'}, 'Location','best');
            else
                legend({'MPC','Supervised','RLnom','RLdist'}, 'Location','best');
            end
        end
    end
end

% ========================== Summary helpers ==========================

function r = mk_row(distScale, rolloutIdx, controllerName, m, crashed)
    r = table( ...
        distScale, rolloutIdx, string(controllerName), ...
        m.PosRMSE, m.MaxPosDev, m.FinalPosDev, m.IAEpos, m.StepsCompared, logical(crashed), ...
        'VariableNames', {'DistScale','Rollout','Controller','PosRMSE','MaxPosDev','FinalPosDev','IAEpos','StepsCompared','Crashed'});
end

function m = nearness_metrics(sys, Xbase, Xcand)
% Position-only metrics vs baseline (x,z), over overlapping horizon.
    Ts = get_Ts(sys);
    T = min(size(Xbase,2), size(Xcand,2));

    dx = Xcand(1,1:T) - Xbase(1,1:T);
    dz = Xcand(2,1:T) - Xbase(2,1:T);
    e  = sqrt(dx.^2 + dz.^2);

    m = struct();
    m.PosRMSE       = sqrt(mean(e.^2));
    m.MaxPosDev     = max(e);
    m.FinalPosDev   = e(end);
    m.IAEpos        = sum(e) * Ts;
    m.StepsCompared = T;
end

function plot_summary_vs_disturbance(sumTbl, metricName, ref, distScales)
% Report-friendly figure: (1) metric mean±std vs disturbance scale, (2) crash rate vs scale.
    metricName = string(metricName);
    valid = ["PosRMSE","MaxPosDev","FinalPosDev","IAEpos"];
    if ~any(metricName == valid)
        metricName = "PosRMSE";
    end

    meanVar = metricName + "_mean";
    stdVar  = metricName + "_std";

    controllers = unique(sumTbl.Controller, 'stable');

    f = figure('Name','Summary vs disturbance scale', 'NumberTitle','off', 'Color','w');
    tiledlayout(2,1,'Padding','compact','TileSpacing','compact');

    % --- Panel 1: metric ---
    nexttile; hold on; grid on;
    for i = 1:numel(controllers)
        c = controllers(i);
        Ti = sumTbl(sumTbl.Controller == c, :);
        Ti = sortrows(Ti, 'DistScale');

        x = Ti.DistScale;
        y = Ti.(meanVar);
        e = Ti.(stdVar);

        errorbar(x, y, e, '-o', 'LineWidth', 1.6, 'MarkerSize', 5);
    end
    xlabel('Disturbance scale (multiplier on DistStd/Bias/Clip)');
    ylabel(metricName + " vs nominal MPC");
    title(sprintf('%s to nominal MPC baseline (ref = [%.3g, %.3g])', metricName, ref(1), ref(2)));
    legend(controllers, 'Location','best');

    % --- Panel 2: crash rate ---
    nexttile; hold on; grid on;
    for i = 1:numel(controllers)
        c = controllers(i);
        Ti = sumTbl(sumTbl.Controller == c, :);
        Ti = sortrows(Ti, 'DistScale');
        plot(Ti.DistScale, Ti.CrashRate, '-o', 'LineWidth', 1.6, 'MarkerSize', 5);
    end
    ylim([0 1]);
    xlabel('Disturbance scale (multiplier on DistStd/Bias/Clip)');
    ylabel('Crash rate');
    title('Crash rate across rollouts');
end

% ========================== Simulation ==========================

function [X, U, t, crashed] = simulate_closed_loop_nominal(sys, ctrl, x0, Tsteps)
    Ts = get_Ts(sys);
    X = zeros(sys.nx, Tsteps+1);
    U = zeros(sys.nu, Tsteps);
    x = x0(:);
    X(:,1) = x;
    crashed = false;

    for k = 1:Tsteps
        u = ctrl(x);
        u = u(:);
        if numel(u) ~= sys.nu
            error('Controller returned u with wrong dimension.');
        end
        U(:,k) = u;

        x = step_nominal(sys, x, u);
        X(:,k+1) = x;

        if is_crash(x)
            crashed = true;
            X = X(:,1:k+1);
            U = U(:,1:k);
            break;
        end
    end

    t = (0:size(X,2)-1) * Ts;
end

function [X, U, t, crashed] = simulate_closed_loop_disturbed(sys, ctrl, x0, Tsteps, distOpts)
    Ts = get_Ts(sys);
    X = zeros(sys.nx, Tsteps+1);
    U = zeros(sys.nu, Tsteps);
    x = x0(:);
    X(:,1) = x;
    crashed = false;

    rng(distOpts.seed);
    bias = sample_dist_bias(distOpts.DistBiasStd(:), distOpts.DistClip(:));

    for k = 1:Tsteps
        u = ctrl(x);
        u = u(:);
        if numel(u) ~= sys.nu
            error('Controller returned u with wrong dimension.');
        end
        U(:,k) = u;

        x = step_disturbed(sys, x, u, bias, distOpts);
        X(:,k+1) = x;

        if is_crash(x)
            crashed = true;
            X = X(:,1:k+1);
            U = U(:,1:k);
            break;
        end
    end

    t = (0:size(X,2)-1) * Ts;
end

% ========================== Controllers ==========================

function u = sup_step(supAgent, x, ref, mpc)
    u = sup_predict_numeric(supAgent, x, ref);
    u = clamp(u(:), mpc.u_min(:), mpc.u_max(:));
end

function u = rl_step(rlAgent, x, ref, mpc)
    u = td3bc_predict(rlAgent, x, ref);
    u = clamp(u(:), mpc.u_min(:), mpc.u_max(:));
end

% ========================== Dynamics helpers ==========================

function xNext = step_nominal(sys, x, u)
    if isfield(sys,'step') && ~isempty(sys.step)
        xNext = sys.step(x,u);
    else
        xNext = sys.A*x + sys.B*u;
    end
end

function xNext = step_disturbed(sys, x, u, bias, distOpts)
    if any(distOpts.DistStd(:) ~= 0) || any(distOpts.DistBiasStd(:) ~= 0)
        w = bias + distOpts.DistStd(:).*randn(3,1);
        w = max(min(w, distOpts.DistClip(:)), -distOpts.DistClip(:));
    else
        w = zeros(3,1);
    end

    xNext = step_nominal(sys, x, u);

    % Additive disturbance into [xdot, zdot, thetadot]
    if numel(xNext) >= 6
        xNext(4) = xNext(4) + w(1);
        xNext(5) = xNext(5) + w(2);
        xNext(6) = xNext(6) + w(3);
    end
end

function b = sample_dist_bias(biasStd, clip)
    if isempty(biasStd) || all(biasStd(:) == 0)
        b = zeros(3,1);
        return;
    end
    b = biasStd(:).*randn(3,1);
    b = max(min(b, clip(:)), -clip(:));
end

function Ts = get_Ts(sys)
    if isfield(sys,'Ts') && ~isempty(sys.Ts)
        Ts = sys.Ts;
    else
        Ts = 0.05;
    end
end

% ========================== Policy helpers ==========================

function u = sup_predict_numeric(agentStruct, x, ref2)
    feat = make_obs(x, ref2);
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

function y = clamp(x, lo, hi)
    y = min(max(x, lo), hi);
end

% ========================== Crash condition ==========================

function tf = is_crash(x)
    posMax = 8.0;
    velMax = 10.0;
    thMax  = deg2rad(60);
    wMax   = 15.0;

    tf = false;
    if abs(x(1)) > posMax || abs(x(2)) > posMax || ...
       abs(x(4)) > velMax || abs(x(5)) > velMax || ...
       abs(x(3)) > thMax  || abs(x(6)) > wMax
        tf = true;
    end
end

% ========================== Nearness table helper (single mode) ==========================

function tbl = make_nearness_table(sys, Xbase, varargin)
    Ts = get_Ts(sys);

    names    = strings(numel(varargin),1);
    posRMSE  = zeros(numel(varargin),1);
    maxDev   = zeros(numel(varargin),1);
    finalDev = zeros(numel(varargin),1);
    iaePos   = zeros(numel(varargin),1);
    steps    = zeros(numel(varargin),1);
    crashed  = false(numel(varargin),1);

    xb = Xbase(1,:); zb = Xbase(2,:);

    for k = 1:numel(varargin)
        item = varargin{k};
        names(k) = string(item.name);
        Xk = item.X;
        crashed(k) = logical(item.crashed);

        T = min(size(Xbase,2), size(Xk,2));
        steps(k) = T;

        dx = Xk(1,1:T) - xb(1:T);
        dz = Xk(2,1:T) - zb(1:T);
        e  = sqrt(dx.^2 + dz.^2);

        posRMSE(k)  = sqrt(mean(e.^2));
        maxDev(k)   = max(e);
        finalDev(k) = e(end);
        iaePos(k)   = sum(e) * Ts;
    end

    tbl = table(names, posRMSE, maxDev, finalDev, iaePos, steps, crashed, ...
        'VariableNames', {'Controller','PosRMSE','MaxPosDev','FinalPosDev','IAEpos','StepsCompared','Crashed'});

    tbl = sortrows(tbl, 'PosRMSE', 'ascend');
end
