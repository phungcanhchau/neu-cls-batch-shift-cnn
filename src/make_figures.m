% =========================================================================
% MAKE_FIGURES: DRAWS THE FIGURES OF THE REPORT AT THE SIZE THEY HAVE ON THE A4 PAGE (NO TRAINING)
% Reads only the saved networks results/models/net_v1_*.mat and the image folders in data/.
% Writes results/figures/*.png and the tables table_brightness_by_subset.csv and
% table_selective_prediction.csv (results/tables/). Fig. 4 (left) uses the values of Table V
% (= results/tables/expA_results_summary.csv).
% Every figure is drawn at its physical size (inches) with text >= 7 pt, so it is inserted at 100 %.
%   fig4_experimentA : numbers placed at y = mean + SD + 0.6 (above the error bars)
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
set(groot, 'defaultAxesToolbarVisible', 'off');
set(groot, 'defaultAxesFontSize', 8, 'defaultTextFontSize', 8, 'defaultLegendFontSize', 7.5);
mk = @(w, h) figure('Units', 'inches', 'Position', [1 1 w h], 'Color', 'w');
outDir = figDir;
if ~isfolder(outDir), mkdir(outDir); end
out = @(f) fullfile(outDir, f);
classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
fullNames    = {'Crazing','Inclusion','Patches','Pitted surface','Rolled-in scale','Scratches'};
imds = imageDatastore(fullfile(dataDir, classFolders), 'LabelSource', 'foldernames', 'ReadFcn', @readRaw);
[~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
idx = str2double(regexp(names, '\d+$', 'match', 'once'));
full = @(c) string(fullNames{strcmp(classFolders, char(c))});
R = 300;

%% FIG 1: PREPROCESSING (6.5 x 3.9 in)
f = mk(6.5, 3.5);
tl = tiledlayout(3, 6, 'TileSpacing', 'tight', 'Padding', 'tight');
for k = 1:6
    file = imds.Files{find(imds.Labels == classFolders{k}, 1)};
    I = readRaw(file);  X1 = readStandardized(file);  X9 = readCLAHE(file);
    ax = nexttile(k);      imshow(I, 'Parent', ax);
    title(ax, sprintf('%s\nmean=%.2f\nstd=%.2f', fullNames{k}, mean(I(:)), std(I(:))), 'FontSize', 7);
    ax = nexttile(k + 6);  imshow(X1, [], 'Parent', ax);
    ax = nexttile(k + 12); imshow(X9, [], 'Parent', ax);
end
ylabel(nexttile(1), 'Original', 'FontSize', 7.5);  ylabel(nexttile(7), {'Per-image','standardized'}, 'FontSize', 7.5);
ylabel(nexttile(13), {'CLAHE +','standardized'}, 'FontSize', 7.5);
exportgraphics(f, out('fig1_preprocessing.png'), 'Resolution', R);

%% FIG 4 (left): BRIGHTNESS VS INDEX (3.9 x 2.9 in)
imgs = readall(imds);
mu = cellfun(@(x) 255 * mean(x(:)), imgs);
part = repmat("train", numel(idx), 1); part(idx > 200 & idx <= 250) = "val"; part(idx > 250) = "test";
G = groupsummary(table(imds.Labels, part, mu, 'VariableNames', {'Class', 'Subset', 'MeanGrey'}), ...
    {'Class', 'Subset'}, 'mean', 'MeanGrey');
writetable(G, fullfile(tableDir, 'table_brightness_by_subset.csv'));
f = mk(3.9, 2.9);
lab = categorical(arrayfun(full, imds.Labels), fullNames);
gscatter(idx, mu, lab, [], '.', 7);
xline([200.5 250.5], '--k', 'HandleVisibility', 'off'); ylim([0 285]);
text([200.5 250.5], [268 268], {'train | val', 'val | test'}, 'HorizontalAlignment', 'center', 'FontSize', 7);
xlabel('Image index in file name'); ylabel('Mean grey level (0-255)');
legend('Location', 'southoutside', 'NumColumns', 3, 'Box', 'off', 'FontSize', 7); grid on;
exportgraphics(f, out('fig2_brightness_vs_index.png'), 'Resolution', R);

%% FIG 4 (right): SCRATCHES, TRAIN vs TEST (2.6 x 2.2 in)
f = mk(2.6, 2.2);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile; montage(imgs(imds.Labels == "Scratches" & idx <= 9), 'Parent', ax, 'Size', [3 3]);
title(ax, sprintf('Training\nimages 1-9'), 'FontSize', 7.5);
ax = nexttile; montage(imgs(imds.Labels == "Scratches" & idx >= 292), 'Parent', ax, 'Size', [3 3]);
title(ax, sprintf('Test\nimages 292-300'), 'FontSize', 7.5);
exportgraphics(f, out('fig3_scratches_train_vs_test.png'), 'Resolution', R);

%% FIG 3: EXPERIMENT A (values of Table V of the report), 5.7 x 3.3 in
M  = [91.44 97.44; 97.56 98.56; 98.56 98.89];
SD = [ 4.19  0.38;  0.51  0.51;  0.19  0.19];
gapC0 = 7.11;  gapC1 = 1.44;      % Delta in the report table (computed from unrounded run means)
f = mk(5.7, 3.3);
hb = bar(M, 'grouped'); hold on;
for b = 1:2
    x = hb(b).XEndPoints;
    errorbar(x, M(:,b), SD(:,b), 'k', 'LineStyle', 'none', 'LineWidth', 1);
    % number placed at y = mean + SD + 0.6 (text sits ABOVE that y, so the error bar never overlaps it)
    text(x, M(:,b) + SD(:,b) + 0.6, compose('%.2f', M(:,b)), 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', 'FontSize', 8);
end
hold off; grid on; ylim([75 104]); yticks(75:5:100);
xticklabels(["Contiguous (new batch)", "Interleaved blocks", "Random"]); xtickangle(0);
ylabel('Test accuracy (%)');
legend(["C0: baseline", "C1: per-image standardization"], 'Location', 'southeast');
title(sprintf('Effect of the data split (mean \\pm SD, 3 seeds)\nGap: %.2f \\rightarrow %.2f points', gapC0, gapC1), 'FontSize', 9);
exportgraphics(f, out('fig4_experimentA.png'), 'Resolution', R);

%% LOAD NETWORKS
S0 = load(fullfile(modelDir, 'net_v1_C0_contiguous.mat'));
S9 = load(fullfile(modelDir, 'net_v1_C9_contiguous.mat'));
testFiles = S9.testFiles;  YTest = S9.YTest;
for k = 1:numel(testFiles), q = regexp(testFiles{k}, '[^\\/]+', 'match'); testFiles{k} = fullfile(dataDir, q{end-1}, q{end}); end   % stored paths -> data/

%% FIG 6/7: GRAD-CAM (same size for both: 6.6 x 3.5 in)
for cls = ["Scratches", "Inclusion"]
    sel = find(YTest == cls);
    pick = unique([sel(S0.YPred(sel) ~= cls | S9.YPred(sel) ~= cls); sel], 'stable');
    pick = pick(1:min(5, numel(pick)));
    f = mk(6.6, 3.5);
    tl = tiledlayout(2, numel(pick), 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, "True class: " + cls + "  (top: C0 baseline, bottom: C9 CLAHE + standardization)", 'FontSize', 8);
    for j = 1:numel(pick)
        file = testFiles{pick(j)};  I = readRaw(file);
        [~, nm] = fileparts(file);
        X0 = readRaw(file);         p0 = classify(S0.net, X0);
        X9 = readCLAHE(file);  p9 = classify(S9.net, X9);
        showCam(nexttile(j), I, gradCAM(S0.net, X0, p0), sprintf('%s\nC0: %s', nm, full(p0)));
        showCam(nexttile(j + numel(pick)), I, gradCAM(S9.net, X9, p9), sprintf('C9: %s', full(p9)));
    end
    exportgraphics(f, out("fig5_gradcam_" + cls + ".png"), 'Resolution', R);
end

%% FIG 8: SELECTIVE PREDICTION (5.7 x 3.2 in)
f = mk(5.7, 3.2); hold on;
S = {S0, S9};  labels = ["C0: baseline", "C9: CLAHE + standardization"];  col = [0 0.447 0.741; 0.85 0.325 0.098];
rows = table();
for m = 1:2
    confV = max(S{m}.scoresVal, [], 2);  okV = S{m}.YPredVal == S{m}.YVal;
    confT = max(S{m}.scores, [], 2);     okT = S{m}.YPred == S{m}.YTest;
    t = chooseThreshold(double(confV), okV, 99.5);
    [~, o] = sort(confT, 'descend');
    cov = (1:numel(okT))' / numel(okT) * 100;  accC = cumsum(okT(o)) ./ (1:numel(okT))' * 100;
    plot(cov, accC, 'LineWidth', 1.5, 'Color', col(m,:), 'DisplayName', labels(m));
    a = confT >= t;
    plot(100*mean(a), 100*mean(okT(a)), 'o', 'MarkerSize', 7, 'MarkerFaceColor', col(m,:), ...
        'MarkerEdgeColor', 'k', 'DisplayName', sprintf('threshold %.3f (chosen on validation)', t));
    rows = [rows; table(labels(m), 100*mean(okT), t, 100*mean(a), 100*mean(okT(a)), ...
        sum(~okT & a), sum(~okT & ~a), 'VariableNames', {'Model', 'AccNoReject', 'Threshold', ...
        'Coverage', 'AccAccepted', 'ErrorsPassed', 'ErrorsCaught'})]; %#ok<AGROW>
end
hold off; grid on; box on; xlim([0 100]); ylim([90 101]);
xlabel('Images decided automatically (%)'); ylabel('Accuracy on accepted images (%)');
title('Selective prediction on the new-batch test set', 'FontSize', 9);
legend('Location', 'southwest', 'Box', 'off');
exportgraphics(f, out('fig6_selective_prediction.png'), 'Resolution', R);
disp(rows);
writetable(rows, fullfile(tableDir, 'table_selective_prediction.csv'));

%% FIG 5: TRAINING CURVES (3.1 x 3.3 in) + CONFUSION MATRIX (3.4 x 3.3 in) for the five saved runs
runs = {'C0_contiguous','C0_random','C1_contiguous','C9_contiguous','C9_random'};
desc = struct('C0', "Baseline (no per-image normalization)", 'C1', "Per-image standardization", ...
              'C9', "CLAHE + per-image standardization");
for r = 1:numel(runs)
    S = load(fullfile(modelDir, "net_v1_" + runs{r} + ".mat"));
    yt = double(S.YTest);  yp = double(S.YPred);
    C = confusionmat(yt, yp, 'Order', 1:6);
    acc = mean(yt == yp);
    f = mk(3.4, 3.6);
    ax = axes(f, 'Position', [0.31 0.36 0.50 0.50]);
    imagesc(ax, C); axis(ax, 'image'); hold(ax, 'on');
    cm = [linspace(1,0,64)', linspace(1,0.447,64)', linspace(1,0.741,64)'];  colormap(ax, cm);
    clim(ax, [0 50]);
    for i = 1:6
        for j = 1:6
            if C(i,j) > 0
                tc = 'k'; if C(i,j) > 25, tc = 'w'; end
                text(ax, j, i, num2str(C(i,j)), 'HorizontalAlignment', 'center', 'Color', tc, 'FontSize', 7.5);
            end
        end
        text(ax, 6.75, i, sprintf('%.0f%%', 100*C(i,i)/sum(C(i,:))), 'FontSize', 7.5, 'HorizontalAlignment', 'left');
    end
    text(ax, 6.75, 6.62, 'Recall', 'FontSize', 7.5, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'top', 'FontWeight', 'bold');
    set(ax, 'XTick', 1:6, 'XTickLabel', [], 'YTick', 1:6, 'YTickLabel', [], 'TickLength', [0 0], 'FontSize', 7.5);
    for k = 1:6
        text(ax, k + 0.25, 6.62, fullNames{k}, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'top', 'Rotation', 40, 'FontSize', 7.5);
        text(ax, 0.42, k, fullNames{k}, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', 'FontSize', 7.5);
    end
    xlim(ax, [0.5 7.6]);
    text(ax, 3.5, 9.7, 'Predicted class', 'HorizontalAlignment', 'center', 'FontSize', 8);
    text(ax, -3.4, 3.5, 'True class', 'HorizontalAlignment', 'center', 'Rotation', 90, 'FontSize', 8);
    set(ax, 'Clipping', 'off');
    title(ax, {char(desc.(S.METHOD)), sprintf('%s split | accuracy = %.2f%%', S.SPLIT, 100*acc)}, 'FontSize', 7.5);
    exportgraphics(f, out("cm_v1_" + runs{r} + ".png"), 'Resolution', R);

    info = S.info;  v = ~isnan(info.ValidationLoss);
    f = mk(3.1, 3.6);
    tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    nexttile; hold on;
    plot(info.TrainingLoss, 'Color', [0.65 0.78 0.92]);
    plot(movmean(info.TrainingLoss, 20), 'b', 'LineWidth', 1.2);
    plot(find(v), info.ValidationLoss(v), '-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.2);
    hold off; grid on; ylabel('Loss');
    legend({'Training', 'Training (moving avg.)', 'Validation'}, 'Box', 'off', 'FontSize', 7);
    title({char(desc.(S.METHOD)), [char(S.SPLIT) ' split']}, 'FontSize', 7.5);
    nexttile; hold on;
    plot(movmean(info.TrainingAccuracy, 20), 'b', 'LineWidth', 1.2);
    plot(find(v), info.ValidationAccuracy(v), '-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.2);
    hold off; grid on; ylabel('Accuracy (%)'); xlabel('Iteration');
    legend({'Training (moving avg.)', 'Validation'}, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
    exportgraphics(f, out("train_v1_" + runs{r} + ".png"), 'Resolution', R);
end
disp('Done: figures saved in results/figures/.');

% =========================================================================
function showCam(ax, I, map, ttl)
    imshow(repmat(I, 1, 1, 3), 'Parent', ax); hold(ax, 'on');
    imagesc(ax, map, 'AlphaData', 0.45); colormap(ax, jet); hold(ax, 'off');
    title(ax, ttl, 'FontSize', 7, 'Interpreter', 'none');
end

function t = chooseThreshold(conf, ok, targetAcc)
    cand = [0; unique(conf)];  t = 1;
    for k = 1:numel(cand)
        a = conf >= cand(k);
        if any(a) && 100 * mean(ok(a)) >= targetAcc, t = cand(k); return; end
    end
end
