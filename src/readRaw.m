function x = readRaw(filename)
% READRAW  Read image as 1-channel single in [0, 1] — NO per-image normalization.
% Used as ReadFcn for method C0 (baseline).
    x = im2single(im2gray(imread(filename)));
end
