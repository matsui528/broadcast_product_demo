% Reconstruct a tensor based on CP decomposition
%
% X = CPD(A)
%
% Inputs:
%     A : cell array consists of factor matrices 
%
% Outputs:
%     X : reconstructed tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function X = CPD(A)
    R = size(A{1},2);
    shape = cellfun(@(An) size(An,1), A);
    X = zeros(shape);
    for r = 1:R
        ar = cellfun(@(An) An(:,r), A, 'UniformOutput', 0);
        X  = X + R1D(ar);
    end
end