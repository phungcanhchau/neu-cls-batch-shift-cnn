function x = readStandardized(filename)
% READSTANDARDIZED  Read image (1 channel) and apply per-image standardization:
%   x = (I - mean(I)) / std(I)
% Used as ReadFcn for method C1.
    I = im2single(im2gray(imread(filename)));
    x = (I - mean(I(:))) / (std(I(:)) + 1e-6);
end
