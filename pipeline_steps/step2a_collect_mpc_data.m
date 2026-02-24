function dataset = step2a_collect_mpc_data(sys, mpc, opts)
%{
COLLECT_MPC_DATA  Generates expert data for the imitation learning

Runs multiple episodes of the 2D drone model under MPC control. At each step,
an observation vector and the corresponding MPC input are stored as training data. 
Full trajectories are also logged

Inputs:
  sys   - 2D drone model
  mpc   - MPC controller with step(x, ref)
  opts  - optional settings; missing fields use defaults

Outputs:
  dataset - struct with:
              X, Y     : observation and input data
              Ts, sys  : system info
              meta     : options and timestamp
              episodes : per-episode logs
%}
    rng(7);

    % Unpack values for better readable code
    nx = sys.nx; nu = sys.nu;
    Ts = sys.Ts;

    x_min = mpc.x_min; x_max = mpc.x_max;
    u_min = mpc.u_min; u_max = mpc.u_max;

    Ntot = opts.nEpisodes * opts.episodeLength;
    Xfeat = zeros(nx, Ntot);
    Ylab  = zeros(nu, Ntot);

    episodes(opts.nEpisodes) = struct('ref',[],'X',[],'U',[],'t',[]);

    idx = 0;

    for ep = 1:opts.nEpisodes
        ref2 = [rand_uniform(x_min(1), x_max(1)); rand_uniform(x_min(2), x_max(2))];
        disp(ref2)

        x = opts.x0(:);

        Xlog = zeros(nx, opts.episodeLength+1);
        Ulog = zeros(nu, opts.episodeLength);
        tlog = (0:opts.episodeLength)*Ts;

        Xlog(:,1) = x;

        for k = 1:opts.episodeLength
            [u, ~] = mpc.step(x, ref2);

            idx = idx + 1;
            Xfeat(:, idx) = make_obs(x, ref2); % Observation vector (input of neural network)
            Ylab(:,  idx) = u; % Actuator vector (output of neural network)

            x = sys.A*x + sys.B*u;

            Xlog(:,k+1) = x; % Trajectory
            Ulog(:,k)   = u;
        end

        episodes(ep).ref = ref2;
        episodes(ep).X   = Xlog;
        episodes(ep).U   = Ulog;
        episodes(ep).t   = tlog;
    end

    Xfeat = Xfeat(:,1:idx);
    Ylab  = Ylab(:,1:idx);

    dataset.X = Xfeat; % Observation vectors
    dataset.Y = Ylab;
    dataset.Ts = Ts;
    dataset.sys = sys;
    dataset.meta.opts = opts;
    dataset.meta.created = datestr(now);

    dataset.episodes = episodes;

    save(opts.savePath, 'dataset');
end
