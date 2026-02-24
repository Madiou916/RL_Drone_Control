function obs = make_obs(x, ref)
%{
MAKE_OBS  Converts a state vector into an object vector

The neural networks are not trained using the state vectors from the state space model, because
this would not include the reference points. To include the reference points, the x and z reference
are subtracted from the x and z values from the state vector. That means that the neural networks
are trained on the error signals for the x and z coordinates


Inputs:
  x    - state vector (6×1), where x(1:2) are position components
  ref  - reference vector (2×1), desired position

Outputs:
  obs  - observation vector:
           [ ref(1:2) - x(1:2)   % position error
             x(3:6) ]            % additional state components
%}
    x = x(:);
    ref = ref(:);

    if numel(x) < 6
        error('make_obs: state x must be at least 6x1.');
    end
    if numel(ref) < 2
        error('make_obs: ref must be 2x1.');
    end

    obs = [ref(1:2) - x(1:2); x(3:6)];
end
