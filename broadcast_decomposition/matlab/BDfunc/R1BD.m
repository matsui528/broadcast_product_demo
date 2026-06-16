function X = R1BD(A)

N = length(A);

X = A{1} .* A{2};
for n = 3:N
    X = X .* A{n};
end
