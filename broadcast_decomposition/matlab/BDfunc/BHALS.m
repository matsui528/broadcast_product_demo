% Hierarchical Alternating Least Squares Algorithm for broadcasting decomposition 
%
% [A, cost] = BHALS(X,R)
% [A, cost] = BHALS(X,R,T)
% [A, cost] = BHALS(X,R,T,maxiter)
% [A, cost] = BHALS(X,R,T,maxiter,tol)
%
% Inputs:
%     X : N-th order target tensor
%     R : rank of Broadcast decomposition
%     T : number of (inner loop) iteration for rank-one approximation
%     maxiter : maximum number of iteration
%     tol : value of tolerance for convergence check
% Outputs:
%     A : cell array consists of factor matrices
%         Let all two-term relations be modeled by factor matrices
%       Example:
%         - A{1} is (32, 32,  1, R)-tensor
%         - A{2} is (32,  1, 32, R)-tensor
%         - A{3} is ( 1, 32, 32, R)-tensor
%         - BD = A{1}(:,:,:,1) .* A{2}(:,:,:,1) .* A{3}(:,:,:,1) 
%                + ... + A{1}(:,:,:,R) .* A{2}(:,:,:,R) .* A{3}(:,:,:,R)
%     cost : optimization behavior of cost function
%
% © 2024 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function [A, cost] = BHALS(X,R,T,maxiter,tol)
    if ~exist('T','var'), T = 1; end
    if ~exist('maxiter','var'), maxiter = 10000; end
    if ~exist('tol','var'), tol = 1e-6; end

N       = ndims(X);
shape   = size(X);

% initialize A
l = 1;
for n = 1:N
    for m = n+1:N
        sz = [ones(1,N), R];
        sz(n) = shape(n);
        sz(m) = shape(m);
        A{l} = rand(sz) + 0.1;
        l = l + 1;
    end
end
L = length(A);

E = X - BD(A,R);
obj = norm(E(:))^2;
for iter = 1:maxiter
    for r = 1:R
        if R == 1
            Ar=A;
        else
            Ar = ext_r_slices(A,r);
        end
        Y  = E+R1BD(Ar);
        for t = 1:T
            for l = 1:L
                Ar{l} = BPloo(Y,Ar,l) ./ (BPloo_self(Ar,l) + 1e-16);
                Ar{l} = sign(Ar{l}) .* max(abs(Ar{l}),1e-16);
                % if l == L
                % else
                %     sc = norm(Ar{l}(:));
                %     Ar{l} = Ar{l}/sc;
                %     Ar{L} = sc * Ar{L};
                % end
            end

        end
        E = Y - R1BD(Ar);
        if R==1
            A = Ar;
        else
            A = imp_r_slices(A,Ar,r);
        end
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