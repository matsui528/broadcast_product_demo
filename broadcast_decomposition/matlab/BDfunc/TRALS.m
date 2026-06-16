% Alternating Least Squares Algorithm for TR decomposition with Tikhonov
% regularization
%
% [G, cost] = TRALS(X,R)
% [G, cost] = TRALS(X,R,reg)
% [G, cost] = TRALS(X,R,reg,maxiter)
% [G, cost] = TRALS(X,R,reg,maxiter,tol)
%
% Inputs:
%     X : Nth order target tensor
%     R : rank of TR decomposition
%     reg : regularization parameter
%     maxiter : maximum number of iteration
%     tol : value of tolerance for convergence check
% Outputs:
%     A : cell array consists of factor matrices
%     cost : optimization behavior of cost function
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [G, cost] = TRALS(X,R,reg,maxiter,tol)
    if ~exist('reg','var'), reg = 0; end
    if ~exist('maxiter','var'), maxiter = 10000; end
    if ~exist('tol','var'), tol = 1e-6; end
    N     = ndims(X);
    shape = size(X);
    Rp = [R(N) R];
    for n = 1:N
        G{n} = randn(Rp(n),shape(n),Rp(n+1));
    end
    Xrec = TRD(G);
    obj = norm(X(:) - Xrec(:))^2;
    for iter = 1:maxiter
        for k = 1:N
            Rk= Rp(k)*Rp(k+1);
            Y = unfold(permute(X,circshift(1:N,1-k)),1);
            Z = permute(TRDloo(G,k),circshift(1:N+1,1));
            Z = reshape(Z,[Rk, size(Y,2)]);
            B=Y*Z';
            H=Z*Z';
            A = B / (H + reg*eye(Rk));
            G{k} = permute(reshape(A,[shape(k), Rp(k), Rp(k+1)]),[2 1 3]);
        end
        Xrec = TRD(G);
        obj2 = norm(X(:) - Xrec(:))^2;
        cost(iter) = obj2;
        fprintf('%d : %f \n', iter, obj2);
        if abs(obj - obj2) < tol
            break;
        else
            obj = obj2;
        end
    end
end
  
