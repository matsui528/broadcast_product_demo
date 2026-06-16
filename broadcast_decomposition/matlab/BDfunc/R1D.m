% Reconstruct a tensor based on rank-one decomposition
%
% X = R1D(a)
%
% Inputs:
%     a : cell array consists of factor vectors 
%
% Outputs:
%     X : reconstructed tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function X = R1D(a)
    X = TMall(1,a);
end