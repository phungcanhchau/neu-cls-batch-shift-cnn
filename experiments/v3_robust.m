% =========================================================================
% V3: MAKING THE MODEL MORE ROBUST TO DISTRIBUTION SHIFT
% Test set = CONTIGUOUS split (images 251-300) -> simulates a "new production batch"
% MATLAB R2024b (dlnetwork + trainnet)
% Place the file in the folder with the 6 class folders.  Time: ~2 min x number of runs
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

%% 0b. CHECK: are the test sets of "interleaved" and "random" identical?
% (These two splits gave IDENTICAL confusion matrices -> needs verification)
[~, ~, teI] = splitData(imds, idx, "interleaved");
[~, ~, teR] = splitData(imds, idx, "random");
fprintf('Test images shared by interleaved and random: %d / %d\n', ...
    numel(intersect(teI.Files, teR.Files)), numel(teI.Files));
writecell(teI.Files, fullfile(tableDir, 'test_files_interleaved.txt'));
writecell(teR.Files, fullfile(tableDir, 'test_files_random.txt'));

%% 1. EXPERIMENT CONFIGURATIONS (all tested on the contiguous split)
%            tag              perImageNorm  rot90   photometric
cfgList = {  "C0_raw",          false,      false,  false
             "C1_standardized",     true,       false,  false
             "C2_rot90",       false,      true,   false
             "C3_brightness_contrast",false,      false,  true
             "C4_all",        true,       true,   true  };
nSeeds = 3;     % 3 seeds to report mean ± standard deviation

[imdsTr, imdsVa, imdsTe] = splitData(imds, idx, "contiguous");
results = table();

for i = 1:size(cfgList, 1)
    cfg = struct('tag', cfgList{i,1}, 'perImageNorm', cfgList{i,2}, ...
                 'rot90', cfgList{i,3}, 'photometric', cfgList{i,4});
    for s = 1:nSeeds
        fprintf('\n--- %s | seed %d ---\n', cfg.tag, s);
        rng(s);

        dsTr = transform(imdsTr, @(x, info) trainFcn(x, info, cfg), 'IncludeInfo', true);
        dsVa = transform(imdsVa, @(x, info) evalFcn(x, info, cfg),  'IncludeInfo', true);
        dsTe = transform(imdsTe, @(x) normFcn(im2single(x), cfg));

        net = trainnet(dsTr, buildNet(cfg), "crossentropy", makeOptions(dsVa));

        YPred  = scores2label(minibatchpredict(net, dsTe), classNames);
        YTest  = imdsTe.Labels;
        acc    = mean(YPred == YTest);
        recall = arrayfun(@(k) mean(YPred(YTest == classNames{k}) == classNames{k}), 1:numel(classNames));
        fprintf('>>> %s seed %d: acc = %.2f%%\n', cfg.tag, s, 100*acc);

        row = array2table([s, 100*acc, 100*recall], ...
            'VariableNames', ['Seed'; 'Accuracy'; strcat('Recall_', classNames)]');
        row = addvars(row, cfg.tag, 'Before', 1, 'NewVariableNames', 'Config');
        results = [results; row]; %#ok<AGROW>

        if s == 1
            figure('Name', cfg.tag);
            chartTitle = cfg.tag + sprintf(' (seed 1, acc = %.2f%%)', 100*acc);
            confusionchart(YTest, YPred, 'RowSummary','row-normalized', 'Title', chartTitle);
            exportgraphics(gcf, fullfile(figDir, "cm_v3_" + cfg.tag + ".png"));
        end
    end
end

disp(results);
writetable(results, fullfile(tableDir, 'v3_results_detail.csv'));
summary = groupsummary(results, 'Config', {'mean','std'}, 'Accuracy');
disp(summary);
writetable(summary, fullfile(tableDir, 'v3_results_summary.csv'));

% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================
function [out, info] = trainFcn(x, info, cfg)
    x = im2single(x);                         % [0, 1]
    if cfg.photometric                        % random brightness / contrast
        m = mean(x(:));
        x = (x - m) * (0.7 + 0.6*rand) + m + 0.3*(rand - 0.5);
        x = min(max(x, 0), 1);
    end
    if rand > 0.5, x = fliplr(x); end         % horizontal flip
    if rand > 0.5, x = flipud(x); end         % vertical flip
    if cfg.rot90, x = rot90(x, randi(4) - 1); end   % rotate by 0/90/180/270 degrees
    out = {normFcn(x, cfg), info.Label};
end

function [out, info] = evalFcn(x, info, cfg)
    out = {normFcn(im2single(x), cfg), info.Label};
end

function x = normFcn(x, cfg)
    if cfg.perImageNorm                       % per-image standardization: removes absolute brightness information
        x = (x - mean(x(:))) / (std(x(:)) + 1e-6);
    end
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
