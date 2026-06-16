% all mode tensor-matrix product with transposition without k-th mode
% Y = G \times_1 A{1}' \times_2 A{2}' ... \times_{k-1} A{k-1}' \times_{k+1}
% A{k+1}' ...  \times_N A{N}'
% "loo" means "leave-one-out".
%
% Y = TVloo(X,A,k)
%
% Inputs:
%     X : a tensor
%     A : cell array consists of matrices 
%
% Outputs:
%     Y : result of all-mode product without k-th mode
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function Y = TVloo(X,A,k)
    N  = length(A);
    sh = cellfun(@(a) size(a,1), A);
    Y  = X;
    for n = [1:(k-1), (k+1):N]
        [Y, sh] = TMprod(Y,A{n}',n,sh);
    end
end