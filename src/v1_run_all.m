% =========================================================================
% V1_RUN_ALL: RUN ALL -v1 EXPERIMENTS (R1-R5) AUTOMATICALLY
% Uses trainNetwork + classificationLayer — exactly the training that
% Deep Network Designer (-v1) performs when you press "Train" (same data,
% same 22-layer network, same augmentation, same training options).
% Can be run without the GUI:   matlab -batch "v1_run_all"
%
% Outputs per run <tag> = <METHOD>_<SPLIT>:
%   net_v1_<tag>.mat, cm_v1_<tag>.png, train_v1_<tag>.png, pred_v1_<tag>.csv
% and v1_summary.csv (one row per run). Then run make_figures.m for report figures.
% Needs: readRaw.m, readStandardized.m, readCLAHE.m + the 6 class folders.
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

runs = [ "C0", "contiguous"      % R1 baseline on a new batch
         "C1", "contiguous"      % R2 per-image standardization
         "C9", "contiguous"      % R3 CLAHE + standardization (FINAL)
         "C0", "random"          % R4 baseline on a random split
         "C9", "random" ];       % R5 final method on a random split

if isfile(fullfile(tableDir, 'v1_summary.csv')), delete(fullfile(tableDir, 'v1_summary.csv')); end
tStart = tic;
for r = 1:size(runs, 1)
    METHOD = runs(r, 1);  SPLIT = runs(r, 2);
    fprintf('\n===== R%d: %s | %s  (%.1f min elapsed) =====\n', r, METHOD, SPLIT, toc(tStart)/60);
    runOne(METHOD, SPLIT, r);
end
fprintf('\nAll runs finished in %.1f minutes.\n', toc(tStart)/60);
disp(readtable(fullfile(tableDir, 'v1_summary.csv'), 'TextType', 'string'));

% =========================================================================
function runOne(METHOD, SPLIT, seed)
    % ---- repository paths (relative to the repo root) ----
    root     = fileparts(fileparts(mfilename('fullpath')));
    dataDir  = fullfile(root, "data");                    % NEU-CLS class folders
    modelDir = fullfile(root, "results", "models");
    predDir  = fullfile(root, "results", "predictions");
    tableDir = fullfile(root, "results", "tables");
    figDir   = fullfile(root, "results", "figures");
    cellfun(@(x) isfolder(x) || mkdir(x), {modelDir, predDir, tableDir, figDir});
    % ---------- 1. data + preprocessing ----------
    classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
    switch METHOD
        case "C0", readFcn = @readRaw;        inputNorm = 'zerocenter';
        case "C1", readFcn = @readStandardized;   inputNorm = 'none';
        case "C9", readFcn = @readCLAHE; inputNorm = 'none';
    end
    imds = imageDatastore(fullfile(dataDir, classFolders), 'LabelSource', 'foldernames', 'ReadFcn', readFcn);

    % ---------- 2. split ----------
    [~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
    idx = str2double(regexp(names, '\d+$', 'match', 'once'));
    part = strings(numel(idx), 1);
    if SPLIT == "contiguous"
        part(idx <= 200) = "train"; part(idx > 200 & idx <= 250) = "val"; part(idx > 250) = "test";
    else
        rng(0); cats = categories(imds.Labels);
        for k = 1:numel(cats)
            ii = find(imds.Labels == cats{k}); ii = ii(randperm(numel(ii)));
            part(ii(1:200)) = "train"; part(ii(201:250)) = "val"; part(ii(251:end)) = "test";
        end
    end
    imdsTrain = subset(imds, find(part == "train"));
    imdsVal   = subset(imds, find(part == "val"));
    imdsTest  = subset(imds, find(part == "test"));
    assert(all(countEachLabel(imdsTrain).Count == 200) && all(countEachLabel(imdsTest).Count == 50));

    % ---------- 3. train (same as the app: reflection X/Y, same options) ----------
    aug = imageDataAugmenter('RandXReflection', true, 'RandYReflection', true);
    augTrain = augmentedImageDatastore([200 200], imdsTrain, 'DataAugmentation', aug);
    opts = trainingOptions('adam', 'InitialLearnRate', 1e-3, 'MiniBatchSize', 32, 'MaxEpochs', 30, ...
        'LearnRateSchedule', 'piecewise', 'LearnRateDropFactor', 0.2, 'LearnRateDropPeriod', 10, ...
        'L2Regularization', 1e-4, 'Shuffle', 'every-epoch', ...
        'ValidationData', imdsVal, 'ValidationFrequency', 20, ...
        'OutputNetwork', 'best-validation-loss', 'Plots', 'none', 'Verbose', false);
    rng(seed);
    [net, info] = trainNetwork(augTrain, buildLayers(inputNorm), opts);

    % ---------- 4. evaluate ----------
    names2 = struct('C0', "Baseline (no per-image normalization)", ...
                    'C1', "Per-image standardization", 'C9', "CLAHE + per-image standardization");
    methodName = names2.(METHOD);  tag = METHOD + "_" + SPLIT;
    [YPred, scores] = classify(net, imdsTest);
    YTest = imdsTest.Labels;  classNames = categories(YTest);
    acc = mean(YPred == YTest);
    recall = arrayfun(@(k) mean(YPred(YTest == classNames{k}) == classNames{k}), 1:numel(classNames));
    fprintf('>>> %s | %s split | test accuracy = %.2f%% (%d errors)\n', methodName, SPLIT, 100*acc, sum(YPred ~= YTest));

    f = figure('Visible', 'off');
    confusionchart(YTest, YPred, 'RowSummary', 'row-normalized', ...
        'Title', sprintf('%s | %s split | accuracy = %.2f%%', methodName, SPLIT, 100*acc));
    exportgraphics(f, fullfile(figDir, "cm_v1_" + tag + ".png"), 'Resolution', 200); close(f);

    f = figure('Visible', 'off', 'Position', [100 100 900 600]);
    tiledlayout(2, 1); v = ~isnan(info.ValidationLoss);
    nexttile; hold on;
    plot(info.TrainingLoss, 'Color', [0.65 0.78 0.92]);
    plot(movmean(info.TrainingLoss, 20), 'b', 'LineWidth', 1.5);
    plot(find(v), info.ValidationLoss(v), 'o-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.5);
    hold off; grid on; ylabel('Loss'); title(sprintf('%s | %s split', methodName, SPLIT));
    legend({'Training (per iteration)', 'Training (moving average)', 'Validation'});
    nexttile; hold on;
    plot(movmean(info.TrainingAccuracy, 20), 'b', 'LineWidth', 1.5);
    plot(find(v), info.ValidationAccuracy(v), 'o-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.5);
    hold off; grid on; ylabel('Accuracy (%)'); xlabel('Iteration');
    legend({'Training (moving average)', 'Validation'}, 'Location', 'southeast');
    exportgraphics(f, fullfile(figDir, "train_v1_" + tag + ".png"), 'Resolution', 200); close(f);

    [YPredVal, scoresVal] = classify(net, imdsVal);
    YVal = imdsVal.Labels;  testFiles = imdsTest.Files;  %#ok<NASGU>
    save(fullfile(modelDir, "net_v1_" + tag + ".mat"), 'net', 'info', 'METHOD', 'SPLIT', 'YTest', 'YPred', 'scores', ...
         'YVal', 'YPredVal', 'scoresVal', 'testFiles', 'acc');
    writetable(table(string(imdsTest.Files), YTest, YPred, max(scores, [], 2), ...
        'VariableNames', {'File', 'True', 'Predicted', 'Confidence'}), fullfile(predDir, "pred_v1_" + tag + ".csv"));

    row = array2table([100*acc, sum(YPred ~= YTest), 100*recall], ...
        'VariableNames', ['Accuracy'; 'Errors'; strcat('Recall_', classNames)]');
    row = addvars(row, string(tag), METHOD, SPLIT, methodName, 'Before', 1, ...
        'NewVariableNames', {'Run', 'Method', 'Split', 'Description'});
    if isfile(fullfile(tableDir, 'v1_summary.csv'))
        T = readtable(fullfile(tableDir, 'v1_summary.csv'), 'TextType', 'string'); T(T.Run == tag, :) = []; T = [T; row];
    else
        T = row;
    end
    writetable(T, fullfile(tableDir, 'v1_summary.csv'));
end

function layers = buildLayers(inputNorm)
    layers = [
        imageInputLayer([200 200 1], 'Normalization', inputNorm, 'Name', 'input')
        convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
        batchNormalizationLayer('Name', 'bn3')
        reluLayer('Name', 'relu3')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')
        convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv4')
        batchNormalizationLayer('Name', 'bn4')
        reluLayer('Name', 'relu4')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool4')
        globalAveragePooling2dLayer('Name', 'gap')
        dropoutLayer(0.4, 'Name', 'drop')
        fullyConnectedLayer(6, 'Name', 'fc')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')];
end
