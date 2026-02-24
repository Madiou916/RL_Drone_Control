function sys = step1a_create_planar_quadrotor(Ts, params)
%{
CREATE_PLANAR_QUADROTOR  Build discrete-time linear state space model of the drone

This function creates the linear state space model of the drone. It does so by first defining the
continuous time linear model for the drone. It then discretises this in a very compact manner using
a matrix exponentiation trick involving the M matrix. 

This M matrix consists of four blocks
M = [---------------------------]
    |    Ac      |      Bc      |
    |------------+--------------|
    |     0      |      0       |
    [---------------------------]

Note: Ac = continous time expression for A, Ad = discrete time expression for A

Due to the nature of matrix exponentiation, the exponent of this matrix (multiplied by Ts) will be

Md = exp(M * Ts) = [---------------------------]
                   |    Ad      |      Bd      |
                   |------------+--------------|
                   |     0      |       I      |
                   [---------------------------]

Note: Cd = Cc and Dc = Dd

Inputs:
  Ts        - sampling time (optional, default = 0.05 s)
  paramsIn  - struct with optional fields:
                m   - mass
                Iyy - pitch inertia
                g   - gravity

Outputs:
  sys    - discrete-time state-space model with fields:
             A, B, C, D   - system matrices
             Ts           - sampling time
             nx, nu       - state and input dimensions
  params - struct of physical parameters used (defaults + overrides)
%} 
    % Parameters defining the specific drone
    m = params.m; Iyy = params.Iyy; g = params.g;

    % Construction on continuous time matrices for A and B
    Ac = zeros(6,6);
    Ac(1,4) = 1;
    Ac(2,5) = 1;
    Ac(3,6) = 1;
    Ac(4,3) = -g;

    Bc = zeros(6,2);
    Bc(5,1) = 1/m;
    Bc(6,2) = 1/Iyy;

    % Calculation of discrete time matrices of A and B using exponentiation trick
    nx = size(Ac,1);
    nu = size(Bc,2);
    M = [Ac, Bc; zeros(nu,nx+nu)];
    Md = expm(M*Ts);
    Ad = Md(1:nx, 1:nx);
    Bd = Md(1:nx, nx+1:nx+nu);

    % Save discrete time matrices in sys object
    sys.A  = Ad;
    sys.B  = Bd;
    sys.C  = eye(nx);
    sys.D  = zeros(nx,nu);
    sys.Ts = Ts;
    sys.nx = nx;
    sys.nu = nu;
end
