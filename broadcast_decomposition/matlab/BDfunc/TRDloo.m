% Reconstruct a tensor based on tensor ring decomposition without using
% k-th TR core
%
% A=TRDloo(G,k)
%
% Inputs:
%     G : cell array consists of TR-cores
%     k : k-th core is not used
%
% Outputs:
%     A : reconstructed tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function A=TRDloo(G,k)
N = length(G);
A = G{mod(k,N)+1};
for n = mod(k+1:k+N-2,N)+1
    A = TTprod(A,G{n});
end
end