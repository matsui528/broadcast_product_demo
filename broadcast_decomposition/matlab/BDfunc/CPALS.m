% Alternating Least Squares Algorithm for CP decomposition with Tikhonov
% regularization
%
% Inputs:
%     X : Nth order target tensor
%     R : rank of CP decomposition
%     reg : regularization parameter
%     maxiter : maximum number of iteration
%     tol : value of tolerance for convergence check
% Outputs:
%     A : cell array consists of factor matrices
%     cost : optimization behavior of cost function
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [A, cost] = CPALS(X,R,reg,maxiter,tol)
    if ~exist('reg','var') reg = 0; end
    if ~exist('maxiter','var') maxiter = 10000; end
    if ~exist('tol','var') tol = 1e-6; end
    N     = ndims(X);
    shape = size(X);
    for n = 1:N
        A{n} = randn(size(X,n),R);
    end
    Xrec = CPD(A);
    obj = norm(X(:) - Xrec(:))^2;
    for iter = 1:maxiter
        for k = 1:N
            H = ones(R,R);
            for n = [1:(k-1) (k+1):N]
                H = H .* (A{n}'*A{n});
            end
            B = zeros(shape(k),R);
            for r = 1:R
                ar = cellfun(@(An) An(:,r), A, 'UniformOutput', 0);
                B(:,r) = TVloo(X,ar,k);
            end
            A{k} = B / (H + reg*eye(R));
        end
        Xrec = CPD(A);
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
  
