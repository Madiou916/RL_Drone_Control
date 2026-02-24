function y = clamp(x, lo, hi)
%{
CLAMP  Clamp vector x elementwise to [lo, hi]

Helper function for td3_update_critics. Is used to ensure uMin < action < uMax

Inputs:
  x  - input vector
  lo - lower bounds
  hi - upper bounds

Output:
  y - clamped vector
%}

    y = min(max(x, lo), hi);
end