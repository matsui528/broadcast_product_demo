function X = BD(A,R)

if R == 1
    X = R1BD(A);
else
    Ar = ext_r_slices(A,1);
    X = R1BD(Ar);
    for r = 2:R
        Ar = ext_r_slices(A,r);
        X = X + R1BD(Ar);
    end
end




