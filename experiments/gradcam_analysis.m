% =========================================================================
% ERROR ANALYSIS + GRAD-CAM for the networks C0 (raw) and C1 (per-image standardization)
% Requires: net_v4_C0_raw.mat, net_v4_C1_standardized.mat (saved by v4_c5_c6.m)
% Place the file in the folder with the 6 class folders.  MATLAB R2024b
% =========================================================================
clc; close all;
% ---- repository paths (relative to the repo root) ----
root     = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, "src"));
dataDir  = fullfile(root, "data");                    % NEU-CLS class folders
modelDir = fullfile(root, "results", "models");
predDir  = fullfile(root, "results", "predictions");
tableDir = fullfile(root, "results", "tables");
figDir   = fullfile(root, "results", "figures");
cellfun(@(x) isfolder(x) || mkdir(x), {modelDir, predDir, tableDir, figDir});

%% 0. LOAD DATA + TEST SET (contiguous split: images 251-300)
classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
imds = imageDatastore(fullfile(dataDir, classFolders), ...
    'LabelSource','foldernames', 'ReadFcn', @(f) im2gray(imread(f)));
[~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
idx = str2double(regexp(names, '\d+$', 'match', 'once'));
classNames = categories(imds.Labels);

te     = subset(imds, find(idx > 250));
teIdx  = idx(idx > 250);
YTest  = te.Labels;
imgs   = readall(te);
I      = cellfun(@im2single, imgs, 'UniformOutput', false);
Xall   = cat(4, I{:});                                    % 200x200x1x300

prepC0 = @(X) X;                                          % C0: the network does zerocenter itself
prepC1 = @(X) (X - mean(X, [1 2])) ./ (std(X, 0, [1 2]) + 1e-6);   % C1: per-image standardization

S = load(fullfile(modelDir, 'net_v4_C0_raw.mat'), 'net');      netC0 = S.net;
S = load(fullfile(modelDir, 'net_v4_C1_standardized.mat'), 'net'); netC1 = S.net;

%% 1. RE-PREDICT ON THE TEST SET
[YC0, PC0] = predictAll(netC0, prepC0(Xall), classNames);
[YC1, PC1] = predictAll(netC1, prepC1(Xall), classNames);
fprintf('C0: acc = %.2f%%  |  C1: acc = %.2f%%\n', 100*mean(YC0 == YTest), 100*mean(YC1 == YTest));

%% 2. IMAGES MISCLASSIFIED BY C1 + GRAD-CAM (predicted class)
wrong = find(YC1 ~= YTest);
fprintf('C1 misclassified %d images\n', numel(wrong));
T = table(string(te.Files(wrong)), YTest(wrong), YC1(wrong), max(PC1(wrong,:), [], 2), ...
    'VariableNames', {'File','True','Predicted','Confidence'});
disp(T);  writetable(T, fullfile(tableDir, 'C1_misclassified_images.csv'));

if ~isempty(wrong)
    nCol = min(numel(wrong), 6);
    figure('Name','C1 - anh doan sai', 'Position', [50 50 1400 520]);
    tl = tiledlayout(2, nCol, 'TileSpacing', 'compact');
    title(tl, 'C1: misclassified images (top: original image, bottom: Grad-CAM of the predicted class)');
    for j = 1:nCol
        k = wrong(j);
        X = prepC1(Xall(:,:,:,k));
        c = double(YC1(k));
        ax = nexttile(j);        imshow(I{k}, 'Parent', ax);
        title(ax, sprintf('#%d True: %s', teIdx(k), char(YTest(k))), 'FontSize', 8, 'Interpreter', 'none');
        ax = nexttile(j + nCol); showCam(ax, I{k}, gradCAM(netC1, X, c), ...
            sprintf('Pred: %s (%.0f%%)', char(YC1(k)), 100*PC1(k, c)));
    end
    exportgraphics(gcf, fullfile(figDir, 'GC_C1_misclassified_images.png'));
end

%% 3. REFERENCE IMAGES: Inclusion vs Pitted (training set)
figure('Name','Tham chieu Inclusion vs Pitted', 'Position', [50 50 1100 500]);
tiledlayout(1, 2);
for c = ["Inclusion", "Pitted"]
    sel = find(imds.Labels == c & idx <= 200, 9);
    ax = nexttile; montage(readall(subset(imds, sel)), 'Parent', ax, 'Size', [3 3]);
    title(ax, c + " - train (first 9 images)");
end
exportgraphics(gcf, fullfile(figDir, 'Reference_Inclusion_Pitted.png'));

%% 4. GRAD-CAM COMPARISON C0 vs C1 on the same test images
for cls = ["Inclusion", "Scratches", "Crazing"]
    sel = find(YTest == cls);
    % prefer images misclassified by C0 or C1, then fill up with the first images
    pick = unique([sel(YC0(sel) ~= cls | YC1(sel) ~= cls); sel], 'stable');
    pick = pick(1:min(5, numel(pick)));

    figure('Name', "C0 vs C1 - " + cls, 'Position', [50 50 1400 560]);
    tl = tiledlayout(2, numel(pick), 'TileSpacing', 'compact');
    title(tl, "True class: " + cls + "  (top: C0 raw, bottom: C1 standardized)");
    for j = 1:numel(pick)
        k = pick(j);
        c0 = double(YC0(k));  c1 = double(YC1(k));
        showCam(nexttile(j), I{k}, gradCAM(netC0, prepC0(Xall(:,:,:,k)), c0), ...
            sprintf('#%d C0: %s (%.0f%%)', teIdx(k), char(YC0(k)), 100*PC0(k, c0)));
        showCam(nexttile(j + numel(pick)), I{k}, gradCAM(netC1, prepC1(Xall(:,:,:,k)), c1), ...
            sprintf('C1: %s (%.0f%%)', char(YC1(k)), 100*PC1(k, c1)));
    end
    exportgraphics(gcf, fullfile(figDir, "GC_C0_vs_C1_" + cls + ".png"));
end

% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================
function [Y, P] = predictAll(net, X, classNames)
    P = minibatchpredict(net, X);
    Y = scores2label(P, classNames);
end

function showCam(ax, I, map, ttl)
    imshow(repmat(I, 1, 1, 3), 'Parent', ax);     % RGB image so that the colormap does not interfere
    hold(ax, 'on');
    imagesc(ax, map, 'AlphaData', 0.45);
    colormap(ax, jet);
    hold(ax, 'off');
    title(ax, ttl, 'FontSize', 8, 'Interpreter', 'none');
end
