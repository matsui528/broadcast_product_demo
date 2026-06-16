function A = ext_r_slices(A,r)
    for l = 1:length(A)
        sz = size(A{l});
        Z = squeeze(A{l});
        A{l} = reshape(Z(:,:,r),sz(1:end-1));
    end
end