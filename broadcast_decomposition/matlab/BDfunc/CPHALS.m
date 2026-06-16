% Hierarchical Alternating Least Squares Algorithm for CP decomposition 
%
% [A, cost] = CPHALS(X,R)
% [A, cost] = CPHALS(X,R,T)
% [A, cost] = CPHALS(X,R,T,maxiter)
% [A, cost] = CPHALS(X,R,T,maxiter,tol)
%
% Inputs:
%     X : Nth order target tensor
%     R : rank of CP decomposition
%     T : number of (inner loop) iteration for rank-one approximation
%     maxiter : maximum number of iteration
%     tol : value of tolerance for convergence check
% Outputs:
%     A : cell array consists of factor matrices
%     cost : optimization behavior of cost function
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [A, cost] = CPHALS(X,R,T,maxiter,tol)
    if ~exist('T','var'), T = 1; end
    if ~exist('maxiter','var'), maxiter = 10000; end
    if ~exist('tol','var'), tol = 1e-6; end

N       = ndims(X);
shape   = size(X);

% initialize A
for n = 1:N
    A{n} = randn(shape(n),R);
    nrm = sqrt(sum(A{n}.^2)).^(-1);
    A{n} = A{n} .* nrm;
end

E = X - CPD(A);
obj = norm(E(:))^2;
for iter = 1:maxiter
    for r = 1:R
        ar = cellfun(@(An) An(:,r), A, 'UniformOutput', 0);
        Y  = E+R1D(ar);
        for t = 1:T
            for n = 1:N
                y = TVloo(Y,ar,n);
                ar{n} = y(:)/norm(y(:));
                A{n}(:,r) = ar{n};
            end
        end
        lam = TVall(Y,ar);
        E   = Y - lam*R1D(ar);
        A{1}(:,r) = lam*ar{1};
    end

    obj2 = norm(E(:))^2;
    cost(iter) = obj2;
    
    fprintf('[%d] iter : %d :: %f \n',R,iter,obj2);
    
    if abs(obj - obj2) < tol
        break;
    else
        obj = obj2;
    end
    
end

end