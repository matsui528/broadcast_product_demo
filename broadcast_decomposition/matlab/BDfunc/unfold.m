% Unfolding a tensor to a matrix along with n-th mode
%
% Y = unfold(X, n)
%
% Inputs:
%     X : N-th order tensor
%     n : along with n-th mode
%
% Outputs:
%     Y : matrix (n-th mode unfolding of a tensor X)
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function Y = unfold(X, n)
  N     = ndims(X);
  L     = numel(X);
  col   = size(X,n);
  row   = L/col;
  index = [n, 1:n-1, n+1:N];
  Xp    = permute(X, index);
  Y     = reshape(Xp, [col row]);
end