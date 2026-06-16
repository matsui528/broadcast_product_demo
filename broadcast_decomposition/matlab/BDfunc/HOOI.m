% Higher Order Orthogonal Iteration Algorithm for Tucker decomposition
%
% [G, A, cost] = HOOI(X,R)
% [G, A, cost] = HOOI(X,R,maxiter)
% [G, A, cost] = HOOI(X,R,maxiter,tol)
%
% Inputs:
%     X : Nth order target tensor
%     R : rank of Tucker decomposition
%     maxiter : maximum number of iteration
%     tol : value of tolerance for convergence check
% Outputs:
%     G : core tensor
%     A : cell array consists of factor matrices
%     cost : optimization behavior of cost function
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [G, A, cost] = HOOI(X,R,maxiter,tol)
    if ~exist('maxiter','var'), maxiter = 10000; end
    if ~exist('tol','var'), tol = 1e-6; end
    N     = ndims(X);
    shape = size(X);
    for n = 1:N
        A{n} = orth(randn(shape(n),R(n)));
    end
    G = TVall(X,A);

    % calculate objective function;
    Xrec = TKD(G, A);
    obj = norm(X(:) - Xrec(:))^2;
    %
    for iter = 1:maxiter
        for k = 1:N
            Z = TVloo(X, A, k);
            [U, ~, ~] = svd(unfold(Z, k));
            A{k} = U(:,1:R(k));
        end
        G = TVall(X,A);
        Xrec = TKD(G, A);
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

