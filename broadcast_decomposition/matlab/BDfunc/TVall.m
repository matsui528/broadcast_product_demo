% all mode tensor-matrix product with transposition
% Y = G \times_1 A{1}' \times_2 A{2}' ... \times_N A{N}'
%
% Y = TVall(X,A)
%
% Inputs:
%     X : a tensor
%     A : cell array consists of matrices 
%
% Outputs:
%     Y : result of all-mode product
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function Y = TVall(X,A)
    N  = length(A);
    sh = cellfun(@(a) size(a,1), A);
    Y  = X;
    for n = 1:N
        [Y, sh] = TMprod(Y,A{n}',n,sh);
    end
end