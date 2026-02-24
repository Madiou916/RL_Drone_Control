function nom = rollout_nominal_mpc(sys, mpc, x0, ref, T, umin, umax)
%{
ROLLOUT_NOMINAL_MPC  Simulate MPC controller for T steps.

Create the 'optimal' trajectory, i.e. the trajectory of the MPC in a non disturbed environment

Inputs:
  sys   - 2D drone state space model
  mpc   - MPC controller
  x0    - initial state
  ref   - reference [x; z]
  T     - horizon length
  umin  - lower input bounds
  umax  - upper input bounds

Output:
  nom - struct with fields:
          X (states), U (inputs)
%}

    xNom = x0(:);
    nx = numel(xNom);
    nu = numel(umin);

    X = zeros(nx, T+1);
    U = zeros(nu, T);
    X(:,1) = xNom;

    for k = 1:T
        [u, ~] = mpc.step(xNom, ref);
        u = clamp(u(:), umin, umax);
        U(:,k) = u;
        % xNom = step_nominal(sys, xNom, u);
        xNom = sys.A*xNom + sys.B*u;
        X(:,k+1) = xNom;
    end

    nom = struct('X', X, 'U', U);
end