function mpc = step1a_create_mpc_planar_quadrotor(sys, opts)
%{
CREATE_MPC_PLANAR_QUADROTOR  Build a linear quadratic regulator (LQR) for planar drone model

Construct a finite horizon linear MPC (model predictive control) controller to control the 2D drone
model. The MPC controls a linear model with a quadratic cost function, hence linear quadratic 
regulator (LQR)

Instead of summing over all timesteps and optimize over this sum, all time steps are summarized in 
one big matrix equation. See 

Inputs:
  sys   - discrete-time system struct with fields:
            A, B, nx, nu
  opts  - MPC options struct with fields:
            Np     - prediction horizon
            Nc     - control horizon
            Q, R   - state and input weights
            u_min  - input lower bounds
            u_max  - input upper bounds

Outputs:
  mpc        - MPC controller struct with fields:
                 Np, Nc, Q, R, P
                 u_min, u_max
                 step   - function handle: [u0, info] = step(x0, ref)
%}
    % Unpack values for better readable code
    A  = sys.A;  B  = sys.B;
    nx = sys.nx; nu = sys.nu;

    Np = opts.Np; Nc = opts.Nc;
    Q = opts.Q; R = opts.R;

    % P is the solution of the discrete algebraic Riccati equation
    % It gives a terminal cost at the end of the prediction horizon
    [~, P, ~] = dlqr(A, B, Q, R);

    % Build Qbar
    % Qbar = [Q  0     ...    0  ]
    %        |0  Q  0            |
    %        |0  0  Q            |
    %        |         ...    0  |
    %        [0         0   Q + P]
    Qbar = zeros(nx*Np);
    for k = 1:Np
        if k < Np
            Qk = Q;
        else
            Qk = Q + P;
        end
        Qbar((k-1)*nx+1:k*nx, (k-1)*nx+1:k*nx) = Qk;
    end

    % Build Rbar
    % Rbar = [R  0     ...  0]
    %        |0  R  0        |
    %        |0  0  R        |
    %        |         ...  0|
    %        [0         0   R]
    Rbar = kron(eye(Nc), R);

    % Prediction matrices
    [Sx, Su] = build_prediction_mats(A, B, Np, Nc);

    % Hessian
    H = 2*(Su' * Qbar * Su + Rbar);
    H = (H + H')/2;

    % Input bounds (per input)
    umin = opts.u_min(:);
    umax = opts.u_max(:);
    x_min = opts.x_min(:);
    x_max = opts.x_max(:);

    % Store in struct
    mpc.Np = Np; mpc.Nc = Nc;
    mpc.Q  = Q;  mpc.R = R;  mpc.P = P;
    mpc.u_min = umin; mpc.u_max = umax;
    mpc.x_min = x_min; mpc.x_max = x_max;

    % Store matrices needed in step
    mpc.H    = H;
    mpc.Qbar = Qbar;
    mpc.Sx   = Sx;
    mpc.Su   = Su;

    mpc.step = @step;

    % Nested step function
    function [u0, info] = step(x0, ref)
        % Unpack
        H    = mpc.H;
        Qbar = mpc.Qbar;
        Sx   = mpc.Sx;
        Su   = mpc.Su;

        % Build stacked reference
        ref  = format_ref(ref, nx);      
        Xref = repmat(ref, Np, 1);       

        % Linear term f
        e = Sx*x0 - Xref;
        f = 2*(Su' * Qbar * e);

        % Input bounds stacked over horizon
        Umin = repmat(umin, Nc, 1);      
        Umax = repmat(umax, Nc, 1);

        % State constraints
        Xmin = repmat(x_min, Np, 1); 
        Xmax = repmat(x_max, Np, 1);
        
        Aineq = [ Su; -Su ];
        bineq = [ Xmax - Sx*x0; -(Xmin - Sx*x0) ];

        % Solve QP
        options = optimoptions('quadprog', ...
            'Display', 'off', ...
            'Algorithm', 'interior-point-convex', ...   % fastest for dense MPC QPs
            'TolFun', 1e-3, ...                         % looser objective tolerance
            'TolX', 1e-6, ...                           % looser step tolerance
            'ConstraintTolerance', 1e-4, ...            % relax constraint accuracy
            'MaxIterations', 40);                       % cap iterations aggressively


        [Uopt, fval, exitflag] = quadprog(H, f, Aineq, bineq, [], [], Umin, Umax, [], options);

        info.Uopt     = Uopt;
        info.exitflag = exitflag;
        info.cost     = fval;
        
        % First control move
        u0 = Uopt(1:nu);
    end
end

function ref = format_ref(ref, nx)
%{
FORMAT_REF  Format reference vector for MPC.

Ensures that the reference signal has the right dimensions. If only two dimensions are passed,
the reference is interpreted as a reference on only the x and z values. If the reference has nx=6
dimensions, the reference is interpreted as a reference on all state variables. All other sizes
for reference vectors are invalid

Inputs:
  ref  - reference vector (2×1 or 6×1)
  nx   - number of states in the system

Outputs:
  ref  - formatted reference vector (nx×1)

Errors:
  Throws an error if REF is not 2×1 or nx×1.
%}

    if numel(ref) == 2
        xref = ref(1); zref = ref(2);
        ref = zeros(nx,1);
        ref(1) = xref;
        ref(2) = zref;

    elseif numel(ref) == nx
        ref = ref(:);
    else
        error('ref must be 2x1 or 6x1.');
    end
end

function [Sx, Su] = build_prediction_mats(A, B, Np, Nc)
%{
BUILD_PREDICTION_MATS  Construct MPC prediction matrices Sx and Su.

Builds the stacked prediction matrices used in finite-horizon MPC:
  Sx maps the initial state x0 to the predicted state trajectory.
  Su maps the future control sequence to the predicted state trajectory.

The matrices have the standard lifted form:
    X = Sx * x0 + Su * U
where X stacks all predicted states over Np steps and U stacks the Nc
future control inputs.

Inputs:
  A   - state matrix (nx×nx)
  B   - input matrix (nx×nu)
  Np  - prediction horizon
  Nc  - control horizon

Outputs:
  Sx  - (nx*Np × nx) state-transition prediction matrix
  Su  - (nx*Np × nu*Nc) control-input prediction matrix
%}

    nx = size(A,1);
    nu = size(B,2);

    % Sx calculates every state starting from x0
    % Sx = [ A^1 ]
    %      |-----|
    %      | A^2 |
    %      |-----|
    %      | A^3 |
    %      |-----|
    %      | ... |
    %      |-----|
    %      [A^Np ]
    Sx = zeros(nx*Np, nx);
    for k = 1:Np
        Sx((k-1)*nx+1:k*nx, :) = A^k;
    end

    %   Su = [  B        |   0        |   0        |  ...   ]
    %        | A B       |   B        |   0        |  ...   |
    %        | A^2 B     |  A B       |   B        |  ...   |
    %        | A^3 B     | A^2 B      |  A B       |  ...   |
    %        |   ...     |   ...      |   ...      |  ...   |
    %        [ A^(Np-1)B | A^(Np-2)B  | A^(Np-3)B  |  ...   ]
    Su = zeros(nx*Np, nu*Nc);
    for k = 1:Np
        for j = 1:Nc
            if j <= k
                if k < Nc
                    Su_block = A^(k-j) * B;
                else
                    if j < Nc
                        Su_block = A^(k-j) * B;
                    else
                        Su_block = zeros(nx,nu);
                        for t = (Nc):k
                            Su_block = Su_block + A^(k-t) * B;
                        end
                    end
                end
                Su((k-1)*nx+1:k*nx, (j-1)*nu+1:j*nu) = Su_block;
            end
        end
    end
end


