% all mode tensor-matrix product
% Y = G \times_1 A{1} \times_2 A{2} ... \times_N A{N}
%
% Y = TMall(G,A)
%
% Inputs:
%     G : a tensor
%     A : cell array consists of matrices 
%
% Outputs:
%     X : result of all-mode product
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function Y = TMall(G,A)
N  = length(A);
sh = cellfun(@(a) size(a,2), A);
Y  = G;
for n = 1:N
    [Y, sh] = TMprod(Y,A{n},n,sh);
end