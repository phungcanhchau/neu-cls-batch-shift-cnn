function x = readCLAHE(filename)
% READCLAHE  Read image (1 channel), enhance local contrast with CLAHE
% (adapthisteq), then apply per-image standardization.
% Used as ReadFcn for method C9 (final model). Requires Image Processing Toolbox.
    I = im2single(im2gray(imread(filename)));
    I = adapthisteq(I);                              % contrast-limited adaptive histogram equalization
    x = (I - mean(I(:))) / (std(I(:)) + 1e-6);
end
