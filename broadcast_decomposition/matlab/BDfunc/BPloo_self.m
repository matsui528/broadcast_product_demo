function X = BPloo_self(A,k)
    L = length(A);
    X = 1;
    for l = [1:k-1, k+1:L]
        X = X .* (A{l}.^2);
    end
    sz  = ones(1,ndims(X));
    sza = size(A{k});
    sz(1:length(sza)) = sza;
    md = find(sz == 1);
    X = sum(X,md);
end