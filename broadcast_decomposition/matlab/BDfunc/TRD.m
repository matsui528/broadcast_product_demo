% Reconstruct a tensor based on tensor ring decomposition
%
% A = TRD(G)
%
% Inputs:
%     G : cell array consists of TR-cores
%
% Outputs:
%     A : reconstructed tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function A = TRD(G)
N = length(G);
A = G{1};
for n = 2:N-1
    A = TTprod(A,G{n});
end
A = tensorprod(A,G{N},[1 N+1],[3 1]);
%A = mytensorprod(A,G{N},[1 N+1],[3 1]); %it can be used instead of tensorprod
end