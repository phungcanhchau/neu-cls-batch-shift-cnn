% =========================================================================
% V5: TRYING TO IMPROVE ACCURACY ON THE "NEW BATCH" TEST SET (images 251-300)
%   C1   : reference (per-image standardization, GAP)
%   C8   : C1 + Global MAX Pooling instead of GAP   (keeps the signal of small defects)
%   C9   : C1 + CLAHE (adapthisteq) before standardization (brings out faint streaks)
%   C10  : C1 trained on images 1-250 (train + val), fixed 12 epochs
% 4 configurations x 3 seeds = 12 training runs (~15 min on GPU)
% Place in the folder with the 6 class folders. MATLAB R2024b (dlnetwork + trainnet)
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

classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
imds = imageDatastore(fullfile(dataDir, classFolders), ...
    'LabelSource','foldernames', 'ReadFcn', @(f) im2gray(imread(f)));
[~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
idx = str2double(regexp(names, '\d+$', 'match', 'once'));
classNames = categories(imds.Labels);

imdsTe = subset(imds, find(idx > 250));     % THE TEST SET IS ALWAYS IMAGES 251-300

fields  = {'tag','gmp','clahe','trainval'};
cfgList = { "C1_standardized",  false, false, false
            "C8_maxpool",   true,  false, false
            "C9_clahe",     false, true,  false
            "C10_trainval", false, false, true  };
nSeeds = 3;
results = table();
tStart = tic;

for i = 1:size(cfgList, 1)
    cfg = cell2struct(cfgList(i,:)', fields, 1);
    if cfg.trainval
        imdsTr = subset(imds, find(idx <= 250));  imdsVa = [];
    else
        imdsTr = subset(imds, find(idx <= 200));  imdsVa = subset(imds, find(idx > 200 & idx <= 250));
    end
    for s = 1:nSeeds
        fprintf('\n--- %s | seed %d  (elapsed %.1f min) ---\n', cfg.tag, s, toc(tStart)/60);
        rng(s);
        dsTr = transform(imdsTr, @(x, info) trainFcn(x, info, cfg), 'IncludeInfo', true);
        if isempty(imdsVa), dsVa = []; else
            dsVa = transform(imdsVa, @(x, info) evalFcn(x, info, cfg), 'IncludeInfo', true);
        end
        dsTe = transform(imdsTe, @(x) prepFcn(x, cfg));

        net = trainnet(dsTr, buildNet(cfg), "crossentropy", makeOptions(dsVa));

        P      = minibatchpredict(net, dsTe);
        YPred  = scores2label(P, classNames);
        YTest  = imdsTe.Labels;
        acc    = mean(YPred == YTest);
        recall = arrayfun(@(k) mean(YPred(YTest == classNames{k}) == classNames{k}), 1:numel(classNames));
        fprintf('>>> %s seed %d: acc = %.2f%%  (errors: %d)\n', cfg.tag, s, 100*acc, sum(YPred ~= YTest));

        row = array2table([s, 100*acc, sum(YPred ~= YTest), 100*recall], ...
            'VariableNames', ['Seed'; 'Accuracy'; 'Errors'; strcat('Recall_', classNames)]');
        row = addvars(row, string(cfg.tag), 'Before', 1, 'NewVariableNames', 'Config');
        results = [results; row]; %#ok<AGROW>
        writetable(results, fullfile(tableDir, 'v5_results_detail.csv'));

        if s == 1
            save(fullfile(modelDir, "net_v5_" + cfg.tag + ".mat"), "net");
            f = figure('Visible', 'off');
            confusionchart(YTest, YPred, 'RowSummary', 'row-normalized', ...
                'Title', sprintf('%s (seed 1) | acc = %.2f%%', cfg.tag, 100*acc));
            exportgraphics(f, fullfile(figDir, "cm_v5_" + cfg.tag + ".png"));  close(f);
        end
    end
end

summary = groupsummary(results, 'Config', {'mean','std'}, {'Accuracy','Errors','Recall_Inclusion'});
disp(summary);
writetable(summary, fullfile(tableDir, 'v5_results_summary.csv'));
fprintf('Finished in %.1f min.\n', toc(tStart)/60);

% =========================================================================
function x = prepFcn(x, cfg)
    x = im2single(x);
    if cfg.clahe, x = adapthisteq(x); end               % local contrast enhancement
    x = (x - mean(x(:))) / (std(x(:)) + 1e-6);          % per-image standardization
end

function [out, info] = trainFcn(x, info, cfg)
    x = prepFcn(x, cfg);
    if rand > 0.5, x = fliplr(x); end
    if rand > 0.5, x = flipud(x); end
    out = {x, info.Label};
end

function [out, info] = evalFcn(x, info, cfg)
    out = {prepFcn(x, cfg), info.Label};
end

function net = buildNet(cfg)
    layers = imageInputLayer([200 200 1], 'Normalization', 'none');
    for f = [16 32 64 128]
        layers = [layers
            convolution2dLayer(3, f, 'Padding', 'same')
            batchNormalizationLayer
            reluLayer
            maxPooling2dLayer(2, 'Stride', 2)]; %#ok<AGROW>
    end
    if cfg.gmp, poolLayer = globalMaxPooling2dLayer; else, poolLayer = globalAveragePooling2dLayer; end
    layers = [layers
        poolLayer
        dropoutLayer(0.4)
        fullyConnectedLayer(6)
        softmaxLayer];
    net = dlnetwork(layers);
end

function opts = makeOptions(dsVa)
    if isempty(dsVa)   % C10: no validation -> fixed 12 epochs, lower the learning rate at epoch 8
        opts = trainingOptions('adam', 'InitialLearnRate', 1e-3, ...
            'LearnRateSchedule', 'piecewise', 'LearnRateDropFactor', 0.2, 'LearnRateDropPeriod', 8, ...
            'MaxEpochs', 12, 'MiniBatchSize', 32, 'Shuffle', 'every-epoch', ...
            'L2Regularization', 1e-4, 'Plots', 'none', 'Verbose', false);
    else
        opts = trainingOptions('adam', 'InitialLearnRate', 1e-3, ...
            'LearnRateSchedule', 'piecewise', 'LearnRateDropFactor', 0.2, 'LearnRateDropPeriod', 10, ...
            'MaxEpochs', 30, 'MiniBatchSize', 32, 'Shuffle', 'every-epoch', ...
            'L2Regularization', 1e-4, 'ValidationData', dsVa, 'ValidationFrequency', 20, ...
            'OutputNetwork', 'best-validation-loss', 'Plots', 'none', 'Verbose', false);
    end
end
