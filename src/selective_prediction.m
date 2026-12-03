% SELECTIVE_PREDICTION: reject option based on the maximum softmax score (Table X of the report). NO network inference:
% the scores stored in results/models/net_v1_*.mat are used.
% For the baseline C0 and the final model C9 (contiguous split) the threshold t is the smallest value for which the
% accepted VALIDATION images have at least 99.5 % accuracy; it is then applied unchanged to the test set.
% Output: results/tables/table_selective_prediction.csv (identical to the table written by make_figures.m)
root = fileparts(fileparts(mfilename('fullpath')));
modelDir = fullfile(root, "results", "models");
tableDir = fullfile(root, "results", "tables");
S0 = load(fullfile(modelDir, 'net_v1_C0_contiguous.mat'));
S9 = load(fullfile(modelDir, 'net_v1_C9_contiguous.mat'));
S = {S0, S9};  labels = ["C0: baseline", "C9: CLAHE + standardization"];
rows = table();
for m = 1:2
    confV = max(S{m}.scoresVal, [], 2);  okV = S{m}.YPredVal == S{m}.YVal;
    confT = max(S{m}.scores, [], 2);     okT = S{m}.YPred == S{m}.YTest;
    t = chooseThreshold(double(confV), okV, 99.5);
    a = confT >= t;
    rows = [rows; table(labels(m), 100*mean(okT), t, 100*mean(a), 100*mean(okT(a)), ...
        sum(~okT & a), sum(~okT & ~a), 'VariableNames', {'Model', 'AccNoReject', 'Threshold', ...
        'Coverage', 'AccAccepted', 'ErrorsPassed', 'ErrorsCaught'})]; %#ok<AGROW>
end
disp(rows);
writetable(rows, fullfile(tableDir, 'table_selective_prediction.csv'));

function t = chooseThreshold(conf, ok, targetAcc)
    cand = [0; unique(conf)];  t = 1;
    for k = 1:numel(cand)
        a = conf >= cand(k);
        if any(a) && 100 * mean(ok(a)) >= targetAcc, t = cand(k); return; end
    end
end
