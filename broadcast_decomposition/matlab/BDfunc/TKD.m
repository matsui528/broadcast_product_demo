% Reconstruct a tensor based on Tucker decomposition
%
% X = TKD(G,A)
%
% Inputs:
%     G : core tensor
%     A : cell array consists of factor matrices 
%
% Outputs:
%     X : reconstructed tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function X = TKD(G,A)
X = TMall(G,A);
