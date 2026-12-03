% VERIFY_SAVED_MODELS: re-evaluates the five saved -v1 networks (inference only, NO training) and compares
% the result with the stored predictions (results/predictions/pred_v1_*.csv) and with Table IX of the report.
%
% Contiguous test set = images 251-300 of every class; random test set = the list testFiles stored in the .mat
% (no new split is created). Preprocessing: C0 -> readRaw, C1 -> readStandardized, C9 -> readCLAHE.
% Optional: define dataDir (folder with the six NEU-CLS class folders) before running; default is <repo>/data.
% Output: results/tables/verify_saved_models.csv
maxNumCompThreads(2);   % leave the other cores free
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, "src"));
if ~exist('dataDir', 'var'), dataDir = fullfile(root, "data"); end
modelDir = fullfile(root, "results", "models");
predDir  = fullfile(root, "results", "predictions");
tableDir = fullfile(root, "results", "tables");

runs     = ["C0_contiguous", "C1_contiguous", "C9_contiguous", "C0_random", "C9_random"];
expected = [92.00, 98.33, 99.33, 98.67, 99.00];          % Table IX of the report
classFolders = {'Crazing','Inclusion','Patches','Pitted','Rolled','Scratches'};
rows = table();
for r = 1:numel(runs)
    tag = runs(r);  parts = split(tag, "_");  METHOD = parts(1);  SPLIT = parts(2);
    S = load(fullfile(modelDir, "net_v1_" + tag + ".mat"));
    switch METHOD
        case "C0", readFcn = @readRaw;           wantNorm = "zerocenter";
        case "C1", readFcn = @readStandardized;  wantNorm = "none";
        case "C9", readFcn = @readCLAHE;         wantNorm = "none";
    end
    assert(string(S.net.Layers(1).Normalization) == wantNorm, ...
        '%s: input normalization is "%s", expected "%s"', tag, string(S.net.Layers(1).Normalization), wantNorm);

    if SPLIT == "contiguous"          % images 251-300 of every class
        imds = imageDatastore(fullfile(dataDir, classFolders), 'LabelSource', 'foldernames');
        [~, names] = cellfun(@fileparts, imds.Files, 'UniformOutput', false);
        idx = str2double(regexp(names, '\d+$', 'match', 'once'));
        files = imds.Files(idx > 250);
    else                              % exactly the stored test list
        files = S.testFiles;
        for k = 1:numel(files)
            q = regexp(files{k}, '[^\\/]+', 'match');  files{k} = fullfile(dataDir, q{end-1}, q{end});
        end
    end
    n = numel(files);  YPred = cell(n, 1);  YTrue = cell(n, 1);  key = strings(n, 1);
    for k = 1:n
        YPred{k} = char(classify(S.net, readFcn(files{k}), 'ExecutionEnvironment', 'cpu'));
        q = regexp(files{k}, '[^\\/]+', 'match');  YTrue{k} = q{end-1};  key(k) = string(q{end-1}) + "/" + string(q{end});
    end
    acc = 100 * mean(strcmp(YPred, YTrue));  nErr = sum(~strcmp(YPred, YTrue));

    P = readtable(fullfile(predDir, "pred_v1_" + tag + ".csv"), 'TextType', 'string');
    pk = regexprep(P.File, '^(?:.*[\\/])?([^\\/]+)[\\/]([^\\/]+)$', '$1/$2');
    [tf, loc] = ismember(key, pk);
    nDiff = sum(~tf) + sum(string(YPred(tf)) ~= P.Predicted(loc(tf)));       % images whose label differs from the CSV
    fprintf('%-14s  n=%d  accuracy=%.2f%% (report %.2f%%)  errors=%d  differ from CSV: %d  (CSV rows=%d)\n', ...
        tag, n, acc, expected(r), nErr, nDiff, height(P));
    rows = [rows; table(tag, n, acc, nErr, nDiff, expected(r), 'VariableNames', ...
        {'Run','N','Accuracy','Errors','DiffFromCSV','ReportTableIX'})]; %#ok<AGROW>
end
disp(rows);
writetable(rows, fullfile(tableDir, 'verify_saved_models.csv'));
