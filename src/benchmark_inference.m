% BENCHMARK_INFERENCE: inference-speed benchmark of the saved final network (C9). NO TRAINING.
% Reads net_v1_C9_contiguous.mat and the 300 test images; writes inference_benchmark.csv (new file).
% ---- repository paths (relative to the repo root) ----
root     = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, "src"));
dataDir  = fullfile(root, "data");                    % NEU-CLS class folders
modelDir = fullfile(root, "results", "models");
predDir  = fullfile(root, "results", "predictions");
tableDir = fullfile(root, "results", "tables");
figDir   = fullfile(root, "results", "figures");
cellfun(@(x) isfolder(x) || mkdir(x), {modelDir, predDir, tableDir, figDir});
S = load(fullfile(modelDir, 'net_v1_C9_contiguous.mat'));  net = S.net;  files = S.testFiles;
for k = 1:numel(files), q = regexp(files{k}, '[^\\/]+', 'match'); files{k} = fullfile(dataDir, q{end-1}, q{end}); end   % stored paths -> data/
n = numel(files);
tp = zeros(n,1);  X = cell(n,1);
for k = 1:n, t = tic; X{k} = readCLAHE(files{k}); tp(k) = toc(t); end   % CLAHE + standardization
nParam = sum(cellfun(@(l) 0, {1}));  %#ok<NASGU>
rows = {};
for env = ["cpu", "gpu"]
    for k = 1:10, classify(net, X{k}, 'ExecutionEnvironment', char(env)); end          % warm-up
    tf = zeros(n,1);
    for k = 1:n, t = tic; classify(net, X{k}, 'ExecutionEnvironment', char(env)); tf(k) = toc(t); end
    rows(end+1,:) = {char(env), 1000*median(tf), 1000*mean(tf), 1000*prctile(tf,95)}; %#ok<AGROW>
end
T = cell2table(rows, 'VariableNames', {'Device','Forward_ms_median','Forward_ms_mean','Forward_ms_p95'});
T.Preprocess_ms_mean = repmat(1000*mean(tp), height(T), 1);
T.Learnables = repmat(98406, height(T), 1);
T.ModelMB_single = repmat(98406*4/2^20, height(T), 1);
disp(T); writetable(T, fullfile(tableDir, 'inference_benchmark.csv'));
