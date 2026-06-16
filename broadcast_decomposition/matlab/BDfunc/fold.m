% Folding a matrix to a tensor along with n-th mode.
% It is an inverse operation for unfold(X,n)
%
% X = fold(Y, n, shape)
%
% Inputs:
%     Y : matrix
%     n : along with n-th mode
%     shape : size of output tensor X
%
% Outputs:
%     X : tensor
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function X = fold(Y, n, shape)
    N = length(shape);             
    perm  = [n, 1:n-1, n+1:N];     
    Xp= reshape(Y, shape(perm));   
    if n==1                        
        perminv=1:N;
    else
        perminv=[2:n 1 n+1:N];
    end
    X = permute(Xp, perminv);
end