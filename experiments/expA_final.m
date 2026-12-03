% =========================================================================
% EXPERIMENT A (OFFICIAL): EFFECT OF THE DATA-SPLITTING PROTOCOL
%   2 configurations (C0 raw, C1 per-image standardization)
% x 3 splits (contiguous, interleaved block, random)
% x 3 seed
% = 18 training runs  (~2 min/run on GPU -> ~35-40 min)
%
% Note: the splits are fixed (rng(0) in splitData); the seed only changes
% weight initialization, mini-batch order and augmentation.
% Results are written to CSV after EVERY run -> data survive an interrupted session.
% MATLAB R2024b (dlnetwork + trainnet). Place the file in the folder with the 6 class folders.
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

%% 0. LOAD DATA
classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
imds = imageDatastore(fullfile(dataDir, classFolders), ...
    'LabelSource','foldernames', 'ReadFcn', @(f) im2gray(imread(f)));
[~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
idx = str2double(regexp(names, '\d+$', 'match', 'once'));
classNames = categories(imds.Labels);

%% 1. EXPERIMENT CONFIGURATION
fields  = {'tag','perImageNorm','rot90','photometric','translate','gamma','scale255'};
cfgList = { "C0_raw",      false, false, false, false, false, false
            "C1_standardized", true,  false, false, false, false, false };
splitList = ["contiguous", "interleaved", "random"];
nSeeds    = 3;

nTotal = numel(splitList) * size(cfgList,1) * nSeeds;
run = 0;
results = table();
tStart = tic;

for sp = splitList
    [imdsTr, imdsVa, imdsTe] = splitData(imds, idx, sp);
    for i = 1:size(cfgList, 1)
        cfg = cell2struct(cfgList(i,:)', fields, 1);
        for s = 1:nSeeds
            run = run + 1;
            fprintf('\n[%2d/%d] Split: %-11s | %-11s | seed %d  (elapsed %.1f min)\n', ...
                run, nTotal, sp, cfg.tag, s, toc(tStart)/60);
            rng(s);

            dsTr = transform(imdsTr, @(x, info) trainFcn(x, info, cfg), 'IncludeInfo', true);
            dsVa = transform(imdsVa, @(x, info) evalFcn(x, info, cfg),  'IncludeInfo', true);
            dsTe = transform(imdsTe, @(x) normFcn(im2single(x), cfg));

            net = trainnet(dsTr, buildNet(cfg), "crossentropy", makeOptions(dsVa));

            YPred  = scores2label(minibatchpredict(net, dsTe), classNames);
            YTest  = imdsTe.Labels;
            acc    = mean(YPred == YTest);
            recall = arrayfun(@(k) mean(YPred(YTest == classNames{k}) == classNames{k}), 1:numel(classNames));
            fprintf('   >>> acc = %.2f%%\n', 100*acc);

            row = array2table([s, 100*acc, 100*recall], ...
                'VariableNames', ['Seed'; 'Accuracy'; strcat('Recall_', classNames)]');
            row = addvars(row, sp, string(cfg.tag), 'Before', 1, ...
                'NewVariableNames', {'Split','Config'});
            results = [results; row]; %#ok<AGROW>
            writetable(results, fullfile(tableDir, 'expA_results_detail.csv'));   % saved right after every run

            if s == 1
                f = figure('Visible', 'off');
                confusionchart(YTest, YPred, 'RowSummary', 'row-normalized', ...
                    'Title', sprintf('%s | split %s | seed 1 | acc = %.2f%%', cfg.tag, sp, 100*acc));
                exportgraphics(f, fullfile(figDir, "cm_expA_" + sp + "_" + cfg.tag + ".png"));
                close(f);
            end
        end
    end
end
fprintf('\nFinished %d runs in %.1f min.\n', nTotal, toc(tStart)/60);

%% 2. SUMMARY TABLE: MEAN ± STANDARD DEVIATION
cfgTags = string(cfgList(:,1))';
M  = zeros(numel(splitList), numel(cfgTags));
SD = zeros(size(M));
for a = 1:numel(splitList)
    for b = 1:numel(cfgTags)
        r = results.Accuracy(results.Split == splitList(a) & results.Config == cfgTags(b));
        M(a,b) = mean(r);  SD(a,b) = std(r);
    end
end

summary = table(splitList', 'VariableNames', {'Split'});
for b = 1:numel(cfgTags)
    summary.(cfgTags(b) + "_mean") = M(:,b);
    summary.(cfgTags(b) + "_std")  = SD(:,b);
    summary.(cfgTags(b))           = compose("%.2f ± %.2f", M(:,b), SD(:,b));
end
disp(summary);
writetable(summary, fullfile(tableDir, 'expA_results_summary.csv'));

% Generalization gap: (random) - (contiguous)
gap = M(splitList == "random", :) - M(splitList == "contiguous", :);
for b = 1:numel(cfgTags)
    fprintf('Gap (random - contiguous) of %s: %.2f points %%\n', cfgTags(b), gap(b));
end

%% 3. BAR CHART + ERROR BARS + INDIVIDUAL RUNS
figure('Name', 'Experiment A', 'Position', [100 100 760 460]);
hb = bar(M, 'grouped');
hold on;
for b = 1:numel(cfgTags)
    x = hb(b).XEndPoints;
    errorbar(x, M(:,b), SD(:,b), 'k', 'LineStyle', 'none', 'LineWidth', 1.2, 'CapSize', 8);
    for a = 1:numel(splitList)
        r = results.Accuracy(results.Split == splitList(a) & results.Config == cfgTags(b));
        plot(x(a) * ones(size(r)), r, 'ko', 'MarkerFaceColor', 'w', 'MarkerSize', 5);
    end
end
hold off;
xticklabels(["Contiguous (new batch)", "Interleaved block", "Random"]);
ylabel('Test accuracy (%)');
ylim([max(0, floor(min(results.Accuracy) / 10) * 10 - 5), 100]);
legend(["C0: raw", "C1: per-image standardization"], 'Location', 'southeast');
title(sprintf('Effect of the data-splitting protocol (mean ± SD, %d seeds)', nSeeds));
grid on;
exportgraphics(gcf, fullfile(figDir, 'expA_chart.png'), 'Resolution', 200);

% =========================================================================
% LOCAL FUNCTIONS (same as v4_c5_c6.m)
% =========================================================================
function [out, info] = trainFcn(x, info, cfg)
    x = im2single(x);
    if cfg.photometric
        m = mean(x(:));
        x = (x - m) * (0.7 + 0.6*rand) + m + 0.3*(rand - 0.5);
        x = min(max(x, 0), 1);
    end
    if cfg.gamma
        x = x .^ (0.7 + 0.7*rand);
    end
    if rand > 0.5, x = fliplr(x); end
    if rand > 0.5, x = flipud(x); end
    if cfg.rot90, x = rot90(x, randi(4) - 1); end
    if cfg.translate
        x = shiftImage(x, randi([-10 10], 1, 2), 0.5);
    end
    out = {normFcn(x, cfg), info.Label};
end

function [out, info] = evalFcn(x, info, cfg)
    out = {normFcn(im2single(x), cfg), info.Label};
end

function x = normFcn(x, cfg)
    if cfg.perImageNorm
        x = (x - mean(x(:))) / (std(x(:)) + 1e-6);
    end
    if cfg.scale255
        x = x * 255;
    end
end

function y = shiftImage(x, d, fillVal)
    [H, W] = size(x);
    y  = fillVal * ones(H, W, 'like', x);
    rs = max(1, 1 + d(2)) : min(H, H + d(2));
    cs = max(1, 1 + d(1)) : min(W, W + d(1));
    y(rs, cs) = x(rs - d(2), cs - d(1));
end

function net = buildNet(cfg)
    if cfg.perImageNorm, normMode = 'none'; else, normMode = 'zerocenter'; end
    layers = imageInputLayer([200 200 1], 'Normalization', normMode);
    for f = [16 32 64 128]
        layers = [layers
            convolution2dLayer(3, f, 'Padding', 'same')
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer(2, 'Stride', 2)]; %#ok<AGROW>
    end
    layers = [layers
        globalAveragePooling2dLayer
        dropoutLayer(0.4)
        fullyConnectedLayer(6)
        softmaxLayer];
    net = dlnetwork(layers);
end

function opts = makeOptions(dsVa)
    opts = trainingOptions('adam', ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.2, ...
        'LearnRateDropPeriod', 10, ...
        'MaxEpochs', 30, ...
        'MiniBatchSize', 32, ...
        'Shuffle', 'every-epoch', ...
        'L2Regularization', 1e-4, ...
        'ValidationData', dsVa, ...
        'ValidationFrequency', 20, ...
        'OutputNetwork', 'best-validation-loss', ...
        'Plots', 'none', ...
        'Verbose', false);
end

function [tr, va, te] = splitData(imds, idx, mode)
    rng(0);
    part = strings(numel(idx), 1);
    cats = categories(imds.Labels);
    switch mode
        case "contiguous"
            part(idx <= 200) = "train";
            part(idx > 200 & idx <= 250) = "val";
            part(idx > 250) = "test";
        case "interleaved"
            blk = ceil(idx / 10);
            for k = 1:numel(cats)
                isC = imds.Labels == cats{k};
                b = randperm(30);
                part(isC & ismember(blk, b(1:20)))  = "train";
                part(isC & ismember(blk, b(21:25))) = "val";
                part(isC & ismember(blk, b(26:30))) = "test";
            end
        case "random"
            for k = 1:numel(cats)
                ii = find(imds.Labels == cats{k});
                ii = ii(randperm(numel(ii)));
                part(ii(1:200))   = "train";
                part(ii(201:250)) = "val";
                part(ii(251:end)) = "test";
            end
    end
    tr = subset(imds, find(part == "train"));
    va = subset(imds, find(part == "val"));
    te = subset(imds, find(part == "test"));
end
