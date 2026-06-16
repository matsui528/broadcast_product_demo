function A = imp_r_slices(A,Ar,r)
    for l = 1:length(A)
        sz = size(A{l});
        Z = squeeze(A{l});
        Zr= squeeze(Ar{l});
        Z(:,:,r) = Zr;
        A{l} = reshape(Z,sz);
    end
end