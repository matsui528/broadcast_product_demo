% n-th mode tensor-matrix product
% Tnew = T \times_n M 
%
% [Tnew, shape_new] = TMprod(T, M, n)
% [Tnew, shape_new] = TMprod(T, M, n, shape)
%
% Inputs:
%     T : a tensor
%     M : a matrix
%     n : n-th mode product
%     shape : size of tensor T (For example, it requires when size of T should be
%     (1,1,1,1) but matlab recognize it as a scalar)
%
% Outputs:
%     Tnew : result of n-th mode tensor-matrix product
%     shape_new : size of tensor Tnew
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [Tnew, shape_new] = TMprod(T, M, n, shape)
    if nargin == 3
        shape = size(T);
    end
    shape_new    = shape;
    shape_new(n) = size(M,1);
    Tn  =unfold(T, n);
    Tnew=fold(M*Tn, n, shape_new);
end