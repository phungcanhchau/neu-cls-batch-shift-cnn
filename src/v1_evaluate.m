% =========================================================================
% V1_EVALUATE: EVALUATE A NETWORK TRAINED IN DEEP NETWORK DESIGNER (-v1)
% Run AFTER: Export -> Export Trained Network and Results
%   (workspace must contain trainedNetwork_1, trainInfoStruct_1 and
%    METHOD, SPLIT, imdsVal, imdsTest from v1_setup_run.m)
% Outputs (English labels):
%   cm_v1_<METHOD>_<SPLIT>.png, train_v1_<METHOD>_<SPLIT>.png,
%   net_v1_<METHOD>_<SPLIT>.mat, pred_v1_<METHOD>_<SPLIT>.csv,
%   v1_summary.csv (one row per run, updated each time)
% =========================================================================

% Pick the MOST RECENT export (trainedNetwork_N with the largest N)
% ---- repository paths (relative to the repo root) ----
root     = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, "src"));
dataDir  = fullfile(root, "data");                    % NEU-CLS class folders
modelDir = fullfile(root, "results", "models");
predDir  = fullfile(root, "results", "predictions");
tableDir = fullfile(root, "results", "tables");
figDir   = fullfile(root, "results", "figures");
cellfun(@(x) isfolder(x) || mkdir(x), {modelDir, predDir, tableDir, figDir});
vars = who('trainedNetwork_*');
assert(~isempty(vars), 'No trainedNetwork_* in workspace. Export the trained network from the app first.');
n = cellfun(@(s) str2double(extractAfter(s, 'trainedNetwork_')), vars);
[~, iMax] = max(n);
net  = eval(vars{iMax});
info = eval(sprintf('trainInfoStruct_%d', n(iMax)));
fprintf('Using %s (most recent export).\n', vars{iMax});

% Safety check: input normalization of the network must match METHOD
expectedNorm = "none"; if METHOD == "C0", expectedNorm = "zerocenter"; end
assert(string(net.Layers(1).Normalization) == expectedNorm, ...
    'Network input Normalization is "%s" but METHOD %s needs "%s". Wrong network or wrong METHOD?', ...
    string(net.Layers(1).Normalization), METHOD, expectedNorm);
tag  = METHOD + "_" + SPLIT;
names = struct('C0', "Baseline (no per-image normalization)", ...
               'C1', "Per-image standardization", ...
               'C9', "CLAHE + per-image standardization");
methodName = names.(METHOD);

%% 1. TEST ACCURACY
[YPred, scores] = classify(net, imdsTest);
YTest = imdsTest.Labels;
classNames = categories(YTest);
acc = mean(YPred == YTest);
recall = arrayfun(@(k) mean(YPred(YTest == classNames{k}) == classNames{k}), 1:numel(classNames));
fprintf('\n>>> %s | %s split | test accuracy = %.2f%% (%d errors)\n', ...
    methodName, SPLIT, 100*acc, sum(YPred ~= YTest));
disp(array2table(100*recall, 'VariableNames', classNames'));

f = figure('Name', "CM " + tag);
confusionchart(YTest, YPred, 'RowSummary', 'row-normalized', ...
    'Title', sprintf('%s | %s split | accuracy = %.2f%%', methodName, SPLIT, 100*acc));
exportgraphics(f, fullfile(figDir, "cm_v1_" + tag + ".png"), 'Resolution', 200);

%% 2. TRAINING CURVES
f = figure('Name', "Training " + tag, 'Position', [100 100 900 600]);
tiledlayout(2, 1);
v = ~isnan(info.ValidationLoss);
nexttile; hold on;
plot(info.TrainingLoss, 'Color', [0.65 0.78 0.92]);
plot(movmean(info.TrainingLoss, 20), 'b', 'LineWidth', 1.5);
plot(find(v), info.ValidationLoss(v), 'o-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.5);
hold off; grid on; ylabel('Loss');
legend({'Training (per iteration)', 'Training (moving average)', 'Validation'});
title(sprintf('%s | %s split', methodName, SPLIT));
nexttile; hold on;
plot(movmean(info.TrainingAccuracy, 20), 'b', 'LineWidth', 1.5);
plot(find(v), info.ValidationAccuracy(v), 'o-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.5);
hold off; grid on; ylabel('Accuracy (%)'); xlabel('Iteration');
legend({'Training (moving average)', 'Validation'}, 'Location', 'southeast');
exportgraphics(f, fullfile(figDir, "train_v1_" + tag + ".png"), 'Resolution', 200);

%% 3. SAVE NETWORK + SCORES (used by make_figures.m)
[YPredVal, scoresVal] = classify(net, imdsVal);
YVal = imdsVal.Labels;  testFiles = imdsTest.Files;
save(fullfile(modelDir, "net_v1_" + tag + ".mat"), 'net', 'info', 'METHOD', 'SPLIT', ...
     'YTest', 'YPred', 'scores', 'YVal', 'YPredVal', 'scoresVal', 'testFiles', 'acc');
writetable(table(string(testFiles), YTest, YPred, max(scores, [], 2), ...
    'VariableNames', {'File', 'True', 'Predicted', 'Confidence'}), fullfile(predDir, "pred_v1_" + tag + ".csv"));

%% 4. UPDATE SUMMARY TABLE (one row per run)
row = array2table([100*acc, sum(YPred ~= YTest), 100*recall], ...
    'VariableNames', ['Accuracy'; 'Errors'; strcat('Recall_', classNames)]');
row = addvars(row, string(tag), string(METHOD), string(SPLIT), string(methodName), ...
    'Before', 1, 'NewVariableNames', {'Run', 'Method', 'Split', 'Description'});
if isfile(fullfile(tableDir, 'v1_summary.csv'))
    T = readtable(fullfile(tableDir, 'v1_summary.csv'), 'TextType', 'string');
    T(T.Run == tag, :) = [];                     % replace a previous run with the same tag
    T = [T; row];
else
    T = row;
end
writetable(T, fullfile(tableDir, 'v1_summary.csv'));
disp(T(:, {'Run', 'Accuracy', 'Errors'}));
