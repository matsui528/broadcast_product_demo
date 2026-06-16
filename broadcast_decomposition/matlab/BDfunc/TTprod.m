% Product of two tensors contracting last mode of G1 and first mode of G2  
%
% G12 = TTprod(G1,G2)
%
% Inputs:
%     G1 : a tensor
%     G2 : a tensor
%
% Outputs:
%     G12 : result
%
% © 2023 Tatsuya Yokota <t.yokota@nitech.ac.jp>
function G12 = TTprod(G1,G2)

sh1 = size(G1);
sh2 = size(G2);
if numel(G1) == 1 || numel(G2) == 1
    G12 = G1*G2;
elseif sh2(1) == 1
    sh12 = [sh1 sh2(2:end)];
    G12 = reshape(G1(:)*reshape(G2,[1 numel(G2)]), sh12);
else
    sh12 = [sh1(1:end-1) sh2(2:end)];
    G1m  = reshape(G1,[prod(sh1(1:end-1)), sh1(end)]);
    G2m  = reshape(G2, [sh2(1), prod(sh2(2:end))]);
    G12  = reshape(G1m * G2m, sh12);
end

end